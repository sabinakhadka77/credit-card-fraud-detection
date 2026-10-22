"""
ui/settings.py

Section 33A (Settings screen, admin only) — the last of the runtime
control panels. Every value saved here is read live by the engine on the
very next call, because the engine always reads through
src.database.crud::get_setting()/get_risk_thresholds()/get_active_model_key()
rather than caching a config value at import time:

  * Risk Thresholds  -> src.detection.risk_classifier.get_risk_thresholds()
  * Active Model     -> src.detection.fraud_detector.get_active_model_key()
  * Simulation Speed -> read by ui/live_monitor.py as the default interval
  * Logging Level     -> src.utils.logging_setup.set_log_level()

Active Model is restricted to models actually trained on the
'bank_transactions' schema (Section 41) — a model trained on the public
creditcard.csv dataset cannot serve live predictions (see
src/models/predictor.py's UnsupportedModelSchemaError), so it is simply
not offered here rather than letting the admin pick something that would
fail on the next transaction.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime

from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from config.settings import (
    ALLOWED_SIMULATION_INTERVALS,
    DATABASE_DIR,
    DATABASE_PATH,
    IMPLEMENTED_MODELS,
    model_meta_path,
)
from src.database import crud
from src.detection.risk_classifier import RiskThresholds, classify_risk
from src.utils.logging_setup import get_logger, set_log_level

LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"]

logger = get_logger()


def create_page(session, db_path=None) -> QWidget:
    return _SettingsPage(session, db_path=db_path)


def _bank_schema_trained_models() -> list[str]:
    """Model keys actually trained on the bank_transactions schema —
    the only ones usable for live inference (Section 41)."""
    usable = []
    for key in IMPLEMENTED_MODELS:
        meta_path = model_meta_path(key)
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("schema") == "bank_transactions":
            usable.append(key)
    return usable


class _SettingsPage(QWidget):
    def __init__(self, session, db_path=None, parent=None):
        super().__init__(parent)
        self.session = session
        self.db_path = db_path
        self._build()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(16)

        title = QLabel("Settings")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        layout.addWidget(self._build_thresholds_box())
        layout.addWidget(self._build_model_box())
        layout.addWidget(self._build_simulation_box())
        layout.addWidget(self._build_database_box())
        layout.addWidget(self._build_logging_box())
        layout.addStretch()

    # ------------------------------------------------------------------
    def _build_thresholds_box(self) -> QGroupBox:
        box = QGroupBox("Risk Thresholds (project-defined — Section 26, not an official banking standard)")
        form = QFormLayout(box)

        low = float(crud.get_setting("risk_threshold_low_max", "0.30", db_path=self.db_path))
        medium = float(crud.get_setting("risk_threshold_medium_max", "0.70", db_path=self.db_path))
        high = float(crud.get_setting("risk_threshold_high_max", "0.90", db_path=self.db_path))

        self.low_spin = self._pct_spin(low)
        self.medium_spin = self._pct_spin(medium)
        self.high_spin = self._pct_spin(high)

        form.addRow("LOW below", self.low_spin)
        form.addRow("MEDIUM below", self.medium_spin)
        form.addRow("HIGH below (>= this is CRITICAL)", self.high_spin)

        # --- Threshold Impact Preview (doc item 10) --------------------
        # Recomputed live against ACTUAL historical prediction scores as
        # the admin drags the spinners, before anything is saved -- makes
        # the lower-threshold/more-alerts vs higher-threshold/fewer-alerts
        # trade-off concrete instead of only describable in words.
        self._all_scores = crud.list_all_rule_scores(db_path=self.db_path)
        self.impact_label = QLabel("")
        self.impact_label.setWordWrap(True)
        self.impact_label.setStyleSheet("color: #4A5568; font-size: 11px;")
        form.addRow(QLabel("Threshold Impact Preview (live, against historical transactions)"))
        form.addRow(self.impact_label)

        tradeoff = QLabel(
            "Lower thresholds \u2192 more transactions flagged MEDIUM/HIGH/CRITICAL "
            "(catches more fraud, but more legitimate transactions get reviewed). "
            "Higher thresholds \u2192 fewer false alarms, but more fraud may be missed."
        )
        tradeoff.setWordWrap(True)
        tradeoff.setStyleSheet("color: #6B7688; font-size: 10px;")
        form.addRow(tradeoff)

        for spin in (self.low_spin, self.medium_spin, self.high_spin):
            spin.valueChanged.connect(self._update_impact_preview)
        self._update_impact_preview()

        self.threshold_error = QLabel("")
        self.threshold_error.setStyleSheet("color: #C62828;")
        form.addRow(self.threshold_error)

        save_btn = QPushButton("Save Thresholds")
        save_btn.clicked.connect(self._save_thresholds)
        form.addRow(save_btn)
        return box

    @staticmethod
    def _pct_spin(value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(1.0, 99.0)
        spin.setSuffix("%")
        spin.setDecimals(0)
        spin.setValue(round(value * 100))
        return spin

    def _update_impact_preview(self) -> None:
        if not self._all_scores:
            self.impact_label.setText("No historical predictions yet \u2014 process some transactions first.")
            return
        low, medium, high = (
            self.low_spin.value() / 100.0, self.medium_spin.value() / 100.0, self.high_spin.value() / 100.0,
        )
        if not (0.0 < low < medium < high < 1.0):
            self.impact_label.setText("Enter valid LOW < MEDIUM < HIGH values to preview their impact.")
            return
        thresholds = RiskThresholds(low_max=low, medium_max=medium, high_max=high)
        counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        for score in self._all_scores:
            counts[classify_risk(score, thresholds=thresholds)] += 1
        total = len(self._all_scores)
        alerts = counts["HIGH"] + counts["CRITICAL"]
        self.impact_label.setText(
            f"Against {total} historical prediction(s): "
            f"LOW {counts['LOW']} \u00b7 MEDIUM {counts['MEDIUM']} \u00b7 HIGH {counts['HIGH']} \u00b7 "
            f"CRITICAL {counts['CRITICAL']}  \u2014  {alerts} would generate a fraud alert "
            f"({alerts / total * 100:.1f}% of all transactions)."
        )

    def _save_thresholds(self) -> None:
        low, medium, high = (
            self.low_spin.value() / 100.0, self.medium_spin.value() / 100.0, self.high_spin.value() / 100.0,
        )
        if not (0.0 < low < medium < high < 1.0):
            self.threshold_error.setText("Thresholds must satisfy LOW < MEDIUM < HIGH.")
            return
        self.threshold_error.setText("")
        crud.set_setting("risk_threshold_low_max", str(low), db_path=self.db_path)
        crud.set_setting("risk_threshold_medium_max", str(medium), db_path=self.db_path)
        crud.set_setting("risk_threshold_high_max", str(high), db_path=self.db_path)
        crud.add_audit_log(
            self.session.username, "CHANGE_RISK_THRESHOLD", "app_settings", None,
            f"low={low:.2f} medium={medium:.2f} high={high:.2f}", db_path=self.db_path,
        )
        logger.info("Risk thresholds updated: low=%.2f medium=%.2f high=%.2f", low, medium, high)
        QMessageBox.information(self, "Saved", "Risk thresholds updated. They apply to the next transaction processed.")

    # ------------------------------------------------------------------
    def _build_model_box(self) -> QGroupBox:
        box = QGroupBox("Active Model (Section 20A)")
        form = QFormLayout(box)

        usable = _bank_schema_trained_models()
        self.model_combo = QComboBox()
        if usable:
            for key in usable:
                self.model_combo.addItem(IMPLEMENTED_MODELS[key], key)
            current = crud.get_setting("active_model", db_path=self.db_path)
            idx = self.model_combo.findData(current)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
        else:
            self.model_combo.addItem("No usable trained models yet", None)
            self.model_combo.setEnabled(False)
        form.addRow("Model", self.model_combo)

        # --- Model versioning (doc item 6): every training run is kept as
        # its own permanent artifact, so the admin can roll back to an
        # older version of the SAME model type without retraining. ------
        self.version_combo = QComboBox()
        form.addRow("Version", self.version_combo)
        self.model_combo.currentIndexChanged.connect(self._reload_version_combo)
        self._reload_version_combo()

        note = QLabel(
            "Only models trained on the demo bank-transactions schema (Model Training screen) "
            "appear here — the Live Monitor, Offline Simulator, and manual 'New Transaction' form "
            "all use this one model+version for every prediction."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #6B7688; font-size: 11px;")
        form.addRow(note)

        save_btn = QPushButton("Set Active Model")
        save_btn.clicked.connect(self._save_active_model)
        save_btn.setEnabled(bool(usable))
        form.addRow(save_btn)
        return box

    def _reload_version_combo(self) -> None:
        self.version_combo.clear()
        key = self.model_combo.currentData()
        if not key:
            self.version_combo.addItem("n/a", None)
            self.version_combo.setEnabled(False)
            return
        versions = crud.list_model_versions(key, db_path=self.db_path, live_only=True)
        if not versions:
            self.version_combo.addItem("n/a", None)
            self.version_combo.setEnabled(False)
            return
        self.version_combo.setEnabled(True)
        active_idx = 0
        for i, v in enumerate(versions):
            label = (
                f"v{v['version']} — F1 {v['f1_score']:.3f}, trained {v['training_date']}"
                + (" (active)" if v["is_active"] else "")
            )
            self.version_combo.addItem(label, v["version"])
            if v["is_active"]:
                active_idx = i
        self.version_combo.setCurrentIndex(active_idx)

    def _save_active_model(self) -> None:
        key = self.model_combo.currentData()
        if not key:
            return
        version = self.version_combo.currentData()

        crud.set_setting("active_model", key, db_path=self.db_path)
        crud.add_audit_log(
            self.session.username, "CHANGE_ACTIVE_MODEL", "app_settings", "active_model",
            f"Active model set to {key}", db_path=self.db_path,
        )
        logger.info("Active model changed to '%s'.", key)

        version_note = ""
        if version is not None:
            from src.models.trainer import switch_active_version
            ok = switch_active_version(key, version, db_path=self.db_path)
            if ok:
                crud.add_audit_log(
                    self.session.username, "SWITCH_MODEL_VERSION", "model", key,
                    f"{key} switched to v{version}", db_path=self.db_path,
                )
                version_note = f" (v{version})"
            else:
                QMessageBox.warning(self, "Version Switch Failed", f"Could not activate v{version} for {key}.")

        self._reload_version_combo()
        QMessageBox.information(
            self, "Saved", f"Active model set to {IMPLEMENTED_MODELS.get(key, key)}{version_note}."
        )

    # ------------------------------------------------------------------
    def _build_simulation_box(self) -> QGroupBox:
        box = QGroupBox("Simulation Default Speed")
        form = QFormLayout(box)

        self.speed_combo = QComboBox()
        for secs in ALLOWED_SIMULATION_INTERVALS:
            self.speed_combo.addItem(f"{secs} second{'s' if secs != 1 else ''}", secs)
        current = int(crud.get_setting("simulation_interval_seconds", "2", db_path=self.db_path))
        idx = self.speed_combo.findData(current)
        if idx >= 0:
            self.speed_combo.setCurrentIndex(idx)
        form.addRow("Interval", self.speed_combo)

        save_btn = QPushButton("Save Speed")
        save_btn.clicked.connect(self._save_speed)
        form.addRow(save_btn)
        return box

    def _save_speed(self) -> None:
        secs = self.speed_combo.currentData()
        crud.set_setting("simulation_interval_seconds", str(secs), db_path=self.db_path)
        logger.info("Default simulation interval changed to %ss.", secs)
        QMessageBox.information(self, "Saved", "Default simulation speed updated.")

    # ------------------------------------------------------------------
    def _build_database_box(self) -> QGroupBox:
        box = QGroupBox("Database")
        row = QHBoxLayout(box)

        backup_btn = QPushButton("Backup Database")
        backup_btn.setObjectName("SecondaryButton")
        backup_btn.clicked.connect(self._backup_database)
        row.addWidget(backup_btn)

        reset_btn = QPushButton("Reset Demo Data")
        reset_btn.setObjectName("DangerButton")
        reset_btn.clicked.connect(self._reset_demo_data)
        row.addWidget(reset_btn)

        row.addStretch()
        return box

    def _backup_database(self) -> None:
        if self.db_path is not None:
            QMessageBox.information(self, "Backup", "Backup is only available for the live application database.")
            return
        if not DATABASE_PATH.exists():
            QMessageBox.warning(self, "Backup Failed", "No database file found yet.")
            return

        backups_dir = DATABASE_DIR / "backups"
        backups_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = backups_dir / f"fraud_detection_backup_{ts}.db"
        shutil.copy2(DATABASE_PATH, dest)
        logger.info("Database backed up to %s.", dest)
        QMessageBox.information(self, "Backup Complete", f"Database backed up to:\n{dest}")

    def _reset_demo_data(self) -> None:
        confirm = QMessageBox.question(
            self, "Reset Demo Data",
            "This clears all generated customers, cards, transactions, predictions, and fraud cases, "
            "then regenerates the 20-50 demo customers and 1,000 sample transactions from scratch. "
            "This cannot be undone. Continue?",
        )
        if confirm != QMessageBox.Yes:
            return

        from scripts.generate_demo_data import run as regenerate_demo_data
        try:
            result = regenerate_demo_data(reset=True, db_path=self.db_path)
        except Exception as exc:  # noqa: BLE001 - surfaced to the admin, not swallowed
            logger.exception("Reset Demo Data failed.")
            QMessageBox.critical(self, "Reset Failed", str(exc))
            return

        logger.info(
            "Demo data reset: %s customers, %s cards, %s transactions (%s fraud).",
            result["customers"], result["cards"], result["transactions"], result["fraud_count"],
        )
        crud.add_audit_log(
            self.session.username, "RESET_DEMO_DATA", "database", None,
            f"{result['customers']} customers, {result['transactions']} transactions regenerated",
            db_path=self.db_path,
        )
        QMessageBox.information(
            self, "Reset Complete",
            f"Regenerated {result['customers']} customers, {result['cards']} cards, and "
            f"{result['transactions']} sample transactions ({result['fraud_count']} fraud).",
        )

    # ------------------------------------------------------------------
    def _build_logging_box(self) -> QGroupBox:
        box = QGroupBox("Logging Level")
        form = QFormLayout(box)

        self.log_combo = QComboBox()
        self.log_combo.addItems(LOG_LEVELS)
        current = crud.get_setting("logging_level", "INFO", db_path=self.db_path)
        idx = self.log_combo.findText(current)
        if idx >= 0:
            self.log_combo.setCurrentIndex(idx)
        form.addRow("Level", self.log_combo)

        save_btn = QPushButton("Save Logging Level")
        save_btn.clicked.connect(self._save_log_level)
        form.addRow(save_btn)
        return box

    def _save_log_level(self) -> None:
        level = self.log_combo.currentText()
        crud.set_setting("logging_level", level, db_path=self.db_path)
        set_log_level(level)
        logger.info("Logging level changed to %s.", level)
        QMessageBox.information(self, "Saved", f"Logging level set to {level}.")
