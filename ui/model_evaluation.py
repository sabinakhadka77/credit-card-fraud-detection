"""
ui/model_evaluation.py

Section 19 (Model Evaluation, admin only). Reads back real, previously trained
runs via src.evaluation.saved_runs (grouped BY DATASET, so a run on the demo
data and a run on the 40,000-row synthetic file are never compared as if they
were the same experiment — Section 41/42, nothing here is fabricated).

Three things are shown:
  1. A dataset picker + metric table + bar chart for that dataset's models.
  2. Confusion matrix, feature importance, and REAL ROC/PR/calibration curves
     (from each run's stored curve bundle — see src.evaluation.metrics) for a
     chosen model within that dataset.
  3. If reports/generated/system_evaluation.json exists (produced by
     scripts/run_system_evaluation.py or the "Run System Evaluation" button
     below), a comparison of the ML model alone against the full system
     (ML + rule engine) — the question the per-model metrics above cannot
     answer on their own.
"""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
import seaborn as sns
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from config.settings import EXTERNAL_VALIDATION_DATASET_PATH, GENERATED_REPORTS_DIR, IMPLEMENTED_MODELS
from src.evaluation.external_validation import (
    ExternalDatasetError,
    ExternalSchemaMismatchError,
    evaluate_saved_runs,
    results_to_markdown,
)
from src.evaluation.model_comparison import (
    build_comparison_table,
    calibration_curve_figure,
    get_feature_importance,
    metric_comparison_bar_chart,
    pr_curve_comparison_figure,
    roc_curve_comparison_figure,
    select_best_model,
)
from src.evaluation.saved_runs import SavedRun, load_saved_runs
from src.evaluation.system_evaluation import load_result as load_system_evaluation_result
from src.evaluation.system_evaluation import to_markdown as system_evaluation_markdown
from src.models.predictor import ModelIntegrityError, ModelNotFoundError, load_model


def create_page(session, db_path=None) -> QWidget:
    return _ModelEvaluationPage(db_path=db_path)


def _chart_card(figure: Figure) -> QFrame:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(10, 10, 10, 10)
    canvas = FigureCanvasQTAgg(figure)
    canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    layout.addWidget(canvas)
    return card


def _section_title(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("SectionTitle")
    return lbl


def _confusion_matrix_figure(run: SavedRun, display_name: str) -> Figure:
    m = run.metrics
    matrix = np.array([[m.true_negatives, m.false_positives], [m.false_negatives, m.true_positives]])
    fig = Figure(figsize=(4, 3.4), facecolor="#FFFFFF")
    ax = fig.add_subplot(111)
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Legitimate (0)", "Fraud (1)"], yticklabels=["Legitimate (0)", "Fraud (1)"], ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    title = f"Confusion Matrix — {display_name}"
    if run.n_test_fraud is not None:
        title += f"  (test set: {run.n_test_fraud} fraud)"
    ax.set_title(title)
    fig.tight_layout()
    return fig


class _SystemEvalWorker(QThread):
    finished_run = Signal(dict)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, model_key: str, parent=None):
        super().__init__(parent)
        self.model_key = model_key

    def run(self) -> None:
        try:
            from src.evaluation.system_evaluation import run_system_evaluation, save_result

            result = run_system_evaluation(model_key=self.model_key, progress=self.progress.emit)
            save_result(result, GENERATED_REPORTS_DIR)
            self.finished_run.emit(result)
        except Exception as exc:  # noqa: BLE001 - surfaced to the screen, not swallowed
            self.failed.emit(str(exc))


class _ExternalValidationWorker(QThread):
    finished_run = Signal(list)
    failed = Signal(str)

    def __init__(self, runs: dict, dataset_path, parent=None):
        super().__init__(parent)
        self.runs = runs
        self.dataset_path = Path(dataset_path)

    def run(self) -> None:
        try:
            results = evaluate_saved_runs(self.runs, self.dataset_path)
            if not results:
                raise RuntimeError("None of the selected models could be evaluated (see the application log).")
            self.finished_run.emit(results)
        except (ExternalSchemaMismatchError, ExternalDatasetError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - surfaced to the screen, not swallowed
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _ModelEvaluationPage(QWidget):
    def __init__(self, db_path=None, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self._sys_eval_worker: _SystemEvalWorker | None = None
        self._ext_worker: _ExternalValidationWorker | None = None
        self._ext_custom_path: Path | None = None
        self._build()

    # -- construction ----------------------------------------------------

    def _build(self) -> None:
        self._grouped = load_saved_runs(db_path=self.db_path)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self._content = QWidget()
        self._outer = QVBoxLayout(self._content)
        self._outer.setContentsMargins(20, 16, 20, 20)
        self._outer.setSpacing(16)

        title = QLabel("Model Evaluation")
        title.setObjectName("PageTitle")
        self._outer.addWidget(title)

        if not self._grouped:
            empty = QLabel(
                "No trained models found yet. Train at least one model from the "
                "Model Training screen first."
            )
            empty.setStyleSheet("color: #6B7688;")
            self._outer.addWidget(empty)
        else:
            self._build_dataset_picker()
            self._per_model_row = QVBoxLayout()
            self._outer.addLayout(self._per_model_row)
            self._refresh_dataset(self.dataset_combo.currentData())

        if self._grouped:
            self._build_external_validation_section()
        self._build_system_evaluation_section()

        scroll.setWidget(self._content)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)

    def _build_dataset_picker(self) -> None:
        row = QHBoxLayout()
        row.addWidget(QLabel("Dataset:"))
        self.dataset_combo = QComboBox()
        for dataset_name in sorted(self._grouped):
            self.dataset_combo.addItem(dataset_name, dataset_name)
        self.dataset_combo.currentIndexChanged.connect(
            lambda: self._refresh_dataset(self.dataset_combo.currentData())
        )
        row.addWidget(self.dataset_combo)
        row.addStretch()
        self._outer.addLayout(row)

    # -- per-dataset comparison -------------------------------------------

    def _clear_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                self._clear_layout(item.layout())

    def _refresh_dataset(self, dataset_name: str | None) -> None:
        self._clear_layout(self._per_model_row)
        if dataset_name is None:
            return
        runs: dict[str, SavedRun] = self._grouped.get(dataset_name, {})
        if not runs:
            return

        results = {name: run.metrics for name, run in runs.items()}
        best_key = select_best_model(results)
        best_display = IMPLEMENTED_MODELS.get(best_key, best_key)

        non_live = [r for r in runs.values() if not r.serves_live]
        banner_text = (
            f"<b>{best_display}</b> is the best-performing model trained on this dataset, selected by "
            "F1-score (with PR-AUC / ROC-AUC / recall / precision as tie-breakers) — not by accuracy "
            "alone, since accuracy is a misleading metric on this imbalanced problem (Section 19)."
        )
        if non_live:
            banner_text += (
                " This dataset uses a schema not usable for live prediction, so these results are for "
                "evaluation/comparison only and were never made the active model."
            )
        banner = QLabel(banner_text)
        banner.setWordWrap(True)
        banner.setStyleSheet(
            "background-color: #EAF0FA; border: 1px solid #C7D6EE; border-radius: 6px; padding: 10px;"
        )
        self._per_model_row.addWidget(banner)

        self._per_model_row.addWidget(_section_title("Metric Comparison"))
        comparison_df = build_comparison_table(results)
        comparison_df["display_name"] = comparison_df["model_name"].map(lambda k: IMPLEMENTED_MODELS.get(k, k))

        headers = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Threshold"]
        table = QTableWidget(len(comparison_df), len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        for row, rec in enumerate(comparison_df.to_dict("records")):
            table.setItem(row, 0, QTableWidgetItem(rec["display_name"]))
            table.setItem(row, 1, QTableWidgetItem(f"{rec['accuracy']:.4f}"))
            table.setItem(row, 2, QTableWidgetItem(f"{rec['precision']:.4f}"))
            table.setItem(row, 3, QTableWidgetItem(f"{rec['recall']:.4f}"))
            table.setItem(row, 4, QTableWidgetItem(f"{rec['f1_score']:.4f}"))
            table.setItem(row, 5, QTableWidgetItem(f"{rec['roc_auc']:.4f}"))
            table.setItem(row, 6, QTableWidgetItem(f"{rec['pr_auc']:.4f}"))
            thr = runs[rec["model_name"]].meta.get("threshold", 0.5)
            table.setItem(row, 7, QTableWidgetItem(f"{thr:.3f}"))
        table.setMinimumHeight(40 + 32 * len(comparison_df))
        self._per_model_row.addWidget(table)

        self._per_model_row.addWidget(_chart_card(metric_comparison_bar_chart(comparison_df)))

        curves = {name: run.curves for name, run in runs.items() if run.curves.get("roc", {}).get("fpr")}
        if curves:
            roc_by_model = {IMPLEMENTED_MODELS.get(k, k): v["roc"] for k, v in curves.items()}
            pr_by_model = {IMPLEMENTED_MODELS.get(k, k): v["pr"] for k, v in curves.items()}
            cal_by_model = {IMPLEMENTED_MODELS.get(k, k): v.get("calibration", {}) for k, v in curves.items()}
            curve_row = QHBoxLayout()
            curve_row.addWidget(_chart_card(roc_curve_comparison_figure(roc_by_model)))
            curve_row.addWidget(_chart_card(pr_curve_comparison_figure(pr_by_model)))
            self._per_model_row.addLayout(curve_row)
            if any(c.get("prob_pred") for c in cal_by_model.values()):
                self._per_model_row.addWidget(_section_title("Calibration"))
                self._per_model_row.addWidget(_chart_card(calibration_curve_figure(cal_by_model)))

        self._per_model_row.addWidget(_section_title("Confusion Matrix & Feature Importance"))
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        model_combo = QComboBox()
        for key in runs:
            model_combo.addItem(IMPLEMENTED_MODELS.get(key, key), key)
        model_row.addWidget(model_combo)
        model_row.addStretch()
        self._per_model_row.addLayout(model_row)

        detail_row = QHBoxLayout()
        self._per_model_row.addLayout(detail_row)

        def refresh_detail() -> None:
            self._clear_layout(detail_row)
            key = model_combo.currentData()
            if key is None:
                return
            run = runs[key]
            display_name = IMPLEMENTED_MODELS.get(key, key)
            detail_row.addWidget(_chart_card(_confusion_matrix_figure(run, display_name)))
            try:
                loaded = load_model(key)
                pairs = get_feature_importance(loaded.model, loaded.feature_names)
                if pairs:
                    names, values = zip(*reversed(pairs))
                    fig = Figure(figsize=(5, max(3, 0.3 * len(names))), facecolor="#FFFFFF")
                    ax = fig.add_subplot(111)
                    ax.barh(names, values, color="#1B3A6B")
                    ax.set_xlabel("Importance")
                    ax.set_title(f"Feature Importance — {display_name}")
                    fig.tight_layout()
                    detail_row.addWidget(_chart_card(fig))
                else:
                    note = QLabel("This model does not expose feature importances.")
                    note.setStyleSheet("color: #6B7688;")
                    detail_row.addWidget(note)
            except (ModelNotFoundError, ModelIntegrityError):
                note = QLabel(
                    "This run's model file is not the currently active one for its key, so its "
                    "feature importances can't be loaded — the confusion matrix above still reflects "
                    "the stored evaluation for this run."
                )
                note.setWordWrap(True)
                note.setStyleSheet("color: #6B7688;")
                detail_row.addWidget(note)

        model_combo.currentIndexChanged.connect(refresh_detail)
        refresh_detail()

    # -- external validation (saved models scored on a dataset they never saw) --

    def _build_external_validation_section(self) -> None:
        self._outer.addWidget(_section_title("Test on Another Dataset (External Validation)"))
        note = QLabel(
            "The metrics above come from a 20% split of the SAME file each model trained on. Here the "
            "already-trained models (with their own saved preprocessing and decision threshold) are scored "
            "on a different file they have never seen — nothing is re-trained or re-tuned. The file must "
            "use the same column layout as the training data."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #6B7688; font-size: 11px;")
        self._outer.addWidget(note)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Models trained on:"))
        self.ext_train_combo = QComboBox()
        for dataset_name in sorted(self._grouped):
            self.ext_train_combo.addItem(dataset_name, dataset_name)
        controls.addWidget(self.ext_train_combo)
        controls.addWidget(QLabel("Test on:"))
        self.ext_test_combo = QComboBox()
        if EXTERNAL_VALIDATION_DATASET_PATH.exists():
            self.ext_test_combo.addItem(
                f"{EXTERNAL_VALIDATION_DATASET_PATH.name} (bundled, unseen)", EXTERNAL_VALIDATION_DATASET_PATH
            )
        controls.addWidget(self.ext_test_combo, 1)
        self.ext_browse_button = QPushButton("Browse…")
        self.ext_browse_button.clicked.connect(self._browse_external_dataset)
        controls.addWidget(self.ext_browse_button)
        self.ext_run_button = QPushButton("Run External Validation")
        self.ext_run_button.clicked.connect(self._start_external_validation)
        controls.addWidget(self.ext_run_button)
        self.ext_status = QLabel("")
        self.ext_status.setStyleSheet("color: #6B7688;")
        controls.addWidget(self.ext_status)
        self._outer.addLayout(controls)

        self.ext_view = QTextBrowser()
        self.ext_view.setOpenExternalLinks(False)
        self.ext_view.setMinimumHeight(260)
        self.ext_view.setMarkdown(
            "No external validation run yet. Choose the models and a test file, then click "
            "**Run External Validation**."
        )
        self._outer.addWidget(self.ext_view)

    def _browse_external_dataset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a labelled CSV to test on", "", "CSV files (*.csv)")
        if not path:
            return
        self._ext_custom_path = Path(path)
        self.ext_test_combo.insertItem(0, f"{self._ext_custom_path.name} (chosen file)", self._ext_custom_path)
        self.ext_test_combo.setCurrentIndex(0)

    def _start_external_validation(self) -> None:
        dataset_path = self.ext_test_combo.currentData()
        train_name = self.ext_train_combo.currentData()
        if dataset_path is None:
            QMessageBox.information(self, "Choose a Dataset", "Click Browse… and pick a labelled CSV file to test on.")
            return
        if Path(dataset_path).name == train_name:
            QMessageBox.warning(
                self, "Same Dataset",
                "That is the file these models were trained on, so it would not be an external test. "
                "Choose a different file.",
            )
            return
        self.ext_run_button.setEnabled(False)
        self.ext_status.setText("Scoring…")
        self._ext_worker = _ExternalValidationWorker(self._grouped[train_name], dataset_path)
        self._ext_worker.finished_run.connect(self._on_external_validation_finished)
        self._ext_worker.failed.connect(self._on_external_validation_failed)
        self._ext_worker.start()

    def _on_external_validation_finished(self, results: list) -> None:
        self.ext_run_button.setEnabled(True)
        self.ext_status.setText("Done.")
        self.last_external_results = results
        self.ext_view.setMarkdown(results_to_markdown(results, "saved models"))

    def _on_external_validation_failed(self, message: str) -> None:
        self.ext_run_button.setEnabled(True)
        self.ext_status.setText("Failed.")
        QMessageBox.critical(self, "External Validation Failed", message)

    # -- system evaluation (ML alone vs ML + rule engine) -----------------

    def _build_system_evaluation_section(self) -> None:
        self._outer.addWidget(_section_title("System Evaluation: ML Model Alone vs Full System"))
        note = QLabel(
            "The metrics above score the ML model in isolation. In production, a transaction's risk "
            "level (and whether it is auto-blocked or opens a case) comes from the ML probability PLUS "
            "the behaviour/velocity/device/location rule engine. This section replays labelled synthetic "
            "transactions through the real detection engine to compare the two."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #6B7688; font-size: 11px;")
        self._outer.addWidget(note)

        controls = QHBoxLayout()
        self.sys_eval_model_combo = QComboBox()
        for key, display in IMPLEMENTED_MODELS.items():
            self.sys_eval_model_combo.addItem(display, key)
        controls.addWidget(self.sys_eval_model_combo)
        self.sys_eval_button = QPushButton("Run System Evaluation")
        self.sys_eval_button.clicked.connect(self._start_system_evaluation)
        controls.addWidget(self.sys_eval_button)
        self.sys_eval_status = QLabel("")
        self.sys_eval_status.setStyleSheet("color: #6B7688;")
        controls.addWidget(self.sys_eval_status)
        controls.addStretch()
        self._outer.addLayout(controls)

        self.sys_eval_view = QTextBrowser()
        self.sys_eval_view.setOpenExternalLinks(False)
        self.sys_eval_view.setMinimumHeight(220)
        self._outer.addWidget(self.sys_eval_view)

        existing = load_system_evaluation_result(GENERATED_REPORTS_DIR)
        if existing:
            self._render_system_evaluation(existing)
        else:
            self.sys_eval_view.setMarkdown(
                "No system evaluation has been run yet. Click **Run System Evaluation** above "
                "(takes under a minute) or run `python scripts/run_system_evaluation.py`."
            )

    def _render_system_evaluation(self, result: dict) -> None:
        self.sys_eval_view.setMarkdown(system_evaluation_markdown(result))

    def _start_system_evaluation(self) -> None:
        self.sys_eval_button.setEnabled(False)
        self.sys_eval_status.setText("Starting…")
        self._sys_eval_worker = _SystemEvalWorker(model_key=self.sys_eval_model_combo.currentData())
        self._sys_eval_worker.progress.connect(self.sys_eval_status.setText)
        self._sys_eval_worker.finished_run.connect(self._on_system_evaluation_finished)
        self._sys_eval_worker.failed.connect(self._on_system_evaluation_failed)
        self._sys_eval_worker.start()

    def _on_system_evaluation_finished(self, result: dict) -> None:
        self.sys_eval_button.setEnabled(True)
        self.sys_eval_status.setText("Done.")
        self._render_system_evaluation(result)

    def _on_system_evaluation_failed(self, message: str) -> None:
        self.sys_eval_button.setEnabled(True)
        self.sys_eval_status.setText("Failed.")
        QMessageBox.critical(self, "System Evaluation Failed", message)

    def cleanup(self) -> None:
        for worker in (self._sys_eval_worker, self._ext_worker):
            if worker is not None and worker.isRunning():
                worker.wait(5000)
