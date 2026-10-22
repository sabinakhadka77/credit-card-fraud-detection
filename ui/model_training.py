"""
ui/model_training.py

Section 18 (Model Training screen, admin only). Training can take a
noticeable amount of time (especially against the full public
creditcard.csv), so it runs on a background QThread (_TrainingWorker,
mirroring the pattern in src/detection/simulator_worker.py — Section 22A)
rather than blocking the GUI while sklearn fits.

Uses src.preprocessing.pipeline.prepare_dataset() and
src.models.trainer.train_models() exactly as-is (Phase 4/5) — this screen
is a thin UI over that existing, already-tested pipeline, never a
reimplementation of it.
"""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config.settings import (
    DEMO_TRANSACTIONS_PATH,
    ENGINEERED_DATASET_PATH,
    SYNTHETIC_ENGINEERED_DATASET_PATH,
    TRAINING_DATASET_PATH,
)
from src.models.predictor import clear_model_cache
from src.models.trainer import MODEL_FACTORIES, DISPLAY_NAMES, TrainingOptions, train_models
from src.preprocessing.pipeline import load_dataset, prepare_dataset

IMBALANCE_METHODS = [("SMOTE", "smote"), ("Class Weighting", "class_weight"), ("None", "none")]


def create_page(session, db_path=None) -> QWidget:
    return _ModelTrainingPage(db_path=db_path)


class _TrainingWorker(QThread):
    progress = Signal(str)          # human-readable status line
    finished_training = Signal(list)  # list[TrainingRunResult]
    failed = Signal(str)

    def __init__(self, dataset_path, model_keys, test_size, imbalance_method, db_path=None, parent=None,
                 options: TrainingOptions | None = None):
        super().__init__(parent)
        self.dataset_path = dataset_path
        self.model_keys = model_keys
        self.test_size = test_size
        self.imbalance_method = imbalance_method
        self.db_path = db_path
        self.options = options or TrainingOptions()

    def run(self) -> None:
        try:
            self.progress.emit(f"Loading dataset {self.dataset_path.name}…")
            df = load_dataset(self.dataset_path)

            self.progress.emit("Cleaning, splitting, and preprocessing (train/test split fit on training data only)…")
            prepared = prepare_dataset(df, test_size=self.test_size, imbalance_method=self.imbalance_method)

            extras = []
            if self.options.tune:
                extras.append("hyperparameter search")
            if self.options.cross_validate:
                extras.append(f"{self.options.cv_folds}-fold cross-validation, calibration, threshold tuning")
            suffix = f" (with {' + '.join(extras)} — this can take a while)" if extras else ""
            self.progress.emit(f"Training {len(self.model_keys)} model(s){suffix}…")
            results = train_models(
                self.model_keys, prepared, self.dataset_path.name, db_path=self.db_path, options=self.options
            )

            clear_model_cache()  # so Live Monitor/Settings immediately see the freshly trained bundle
            self.finished_training.emit(results)
        except Exception as exc:  # noqa: BLE001 - surfaced to the screen, not swallowed (Section 36)
            self.failed.emit(str(exc))


class _ModelTrainingPage(QWidget):
    def __init__(self, db_path=None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self.worker: _TrainingWorker | None = None
        self._build()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(14)

        title = QLabel("Model Training")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        form_box = QGroupBox()
        form = QFormLayout(form_box)

        self.dataset_combo = QComboBox()
        self.dataset_combo.addItem(
            f"Demo transactions ({DEMO_TRANSACTIONS_PATH.name}) — usable for live prediction",
            DEMO_TRANSACTIONS_PATH,
        )
        if SYNTHETIC_ENGINEERED_DATASET_PATH.exists():
            self.dataset_combo.addItem(
                f"Synthetic engineered dataset ({SYNTHETIC_ENGINEERED_DATASET_PATH.name}) — real but noisy signal; "
                "evaluation/comparison only",
                SYNTHETIC_ENGINEERED_DATASET_PATH,
            )
        if TRAINING_DATASET_PATH.exists():
            self.dataset_combo.addItem(
                f"Public dataset ({TRAINING_DATASET_PATH.name}) — evaluation/comparison only",
                TRAINING_DATASET_PATH,
            )
        if ENGINEERED_DATASET_PATH.exists():
            self.dataset_combo.addItem(
                f"Weak-signal dataset ({ENGINEERED_DATASET_PATH.name}) — almost no learnable signal (negative "
                "control); evaluation only",
                ENGINEERED_DATASET_PATH,
            )
        form.addRow("Dataset", self.dataset_combo)

        note = QLabel(
            "Only models trained on the demo bank-transactions schema can be selected as the "
            "Active Model for live prediction (Settings). Models trained on either public dataset "
            "(creditcard.csv or credit_card_fraud_detection_100000.csv) use a different feature "
            "schema (Section 41) and are for offline evaluation/comparison only."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #6B7688; font-size: 11px;")
        form.addRow(note)

        models_row = QHBoxLayout()
        self.model_checks: dict[str, QCheckBox] = {}
        for key in MODEL_FACTORIES:
            cb = QCheckBox(DISPLAY_NAMES[key])
            cb.setChecked(True)
            self.model_checks[key] = cb
            models_row.addWidget(cb)
        form.addRow("Models", models_row)

        self.test_size_spin = QSpinBox()
        self.test_size_spin.setRange(10, 40)
        self.test_size_spin.setValue(20)
        self.test_size_spin.setSuffix("%")
        form.addRow("Test Size", self.test_size_spin)

        self.imbalance_combo = QComboBox()
        for label, value in IMBALANCE_METHODS:
            self.imbalance_combo.addItem(label, value)
        form.addRow("Imbalance Handling", self.imbalance_combo)

        self.thorough_check = QCheckBox(
            "Thorough evaluation: stratified cross-validation, probability calibration and a tuned decision threshold"
        )
        self.thorough_check.setChecked(True)
        self.thorough_check.setToolTip(
            "Cross-validation gives a mean ± std instead of one lucky/unlucky split. The threshold and the "
            "calibrator are fitted on out-of-fold training predictions, never on the test set."
        )
        form.addRow("Validation", self.thorough_check)

        self.tune_check = QCheckBox("Also search hyperparameters (randomized search scored on PR-AUC) — much slower")
        self.tune_check.setChecked(False)
        form.addRow("Tuning", self.tune_check)
        self.thorough_check.toggled.connect(self._sync_option_state)
        self._sync_option_state(self.thorough_check.isChecked())

        layout.addWidget(form_box)

        controls = QHBoxLayout()
        self.train_btn = QPushButton("Train Models")
        self.train_btn.clicked.connect(self._start_training)
        controls.addWidget(self.train_btn)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #6B7688;")
        controls.addWidget(self.status_label)
        controls.addStretch()
        layout.addLayout(controls)

        headers = [
            "Model", "Status", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC",
            "Threshold", "CV F1 (mean ± std)", "Live model?", "Time (s)",
        ]
        self.results_table = QTableWidget(0, len(headers))
        self.results_table.setHorizontalHeaderLabels(headers)
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.results_table)

        layout.addStretch()

    def _sync_option_state(self, thorough: bool) -> None:
        """Tuning only makes sense together with cross-validation."""
        self.tune_check.setEnabled(thorough)
        if not thorough:
            self.tune_check.setChecked(False)

    def _build_options(self) -> TrainingOptions:
        if not self.thorough_check.isChecked():
            return TrainingOptions()
        return TrainingOptions.thorough(tune=self.tune_check.isChecked())

    def _start_training(self) -> None:
        selected = [key for key, cb in self.model_checks.items() if cb.isChecked()]
        if not selected:
            QMessageBox.warning(self, "No Models Selected", "Select at least one model to train.")
            return

        dataset_path = self.dataset_combo.currentData()
        self.train_btn.setEnabled(False)
        self.status_label.setText("Starting…")
        self.results_table.setRowCount(0)

        self.worker = _TrainingWorker(
            dataset_path=dataset_path,
            model_keys=selected,
            test_size=self.test_size_spin.value() / 100.0,
            imbalance_method=self.imbalance_combo.currentData(),
            db_path=self.db_path,
            options=self._build_options(),
        )
        self.worker.progress.connect(self.status_label.setText)
        self.worker.finished_training.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_finished(self, results: list) -> None:
        self.train_btn.setEnabled(True)
        self.status_label.setText(f"Training complete — {len(results)} model(s) processed.")

        self.results_table.setRowCount(len(results))
        for row, r in enumerate(results):
            self.results_table.setItem(row, 0, QTableWidgetItem(DISPLAY_NAMES.get(r.model_name, r.model_name)))
            if r.success:
                m = r.metrics
                self.results_table.setItem(row, 1, QTableWidgetItem("Success"))
                self.results_table.setItem(row, 2, QTableWidgetItem(f"{m.accuracy:.4f}"))
                self.results_table.setItem(row, 3, QTableWidgetItem(f"{m.precision:.4f}"))
                self.results_table.setItem(row, 4, QTableWidgetItem(f"{m.recall:.4f}"))
                self.results_table.setItem(row, 5, QTableWidgetItem(f"{m.f1_score:.4f}"))
                self.results_table.setItem(row, 6, QTableWidgetItem(f"{m.roc_auc:.4f}"))
                self.results_table.setItem(row, 7, QTableWidgetItem(f"{m.pr_auc:.4f}"))
                self.results_table.setItem(row, 8, QTableWidgetItem(f"{r.threshold:.3f}"))
                cv_f1 = ((r.cross_validation or {}).get("metrics") or {}).get("f1")
                self.results_table.setItem(
                    row, 9, QTableWidgetItem(f"{cv_f1['mean']:.3f} ± {cv_f1['std']:.3f}" if cv_f1 else "—")
                )
                self.results_table.setItem(
                    row, 10, QTableWidgetItem("Yes" if r.serves_live else "No (evaluation only)")
                )
                self.results_table.setItem(row, 11, QTableWidgetItem(f"{r.training_duration:.2f}"))
            else:
                status_item = QTableWidgetItem(f"Failed: {r.error}")
                status_item.setForeground(QColor("#C62828"))
                self.results_table.setItem(row, 1, status_item)
                self.results_table.setSpan(row, 1, 1, self.results_table.columnCount() - 1)

    def _on_failed(self, message: str) -> None:
        self.train_btn.setEnabled(True)
        self.status_label.setText("Training failed.")
        QMessageBox.critical(self, "Training Failed", message)

    def cleanup(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait(5000)
