"""
tests/test_model_evaluation_ui.py

The Model Evaluation screen must group trained runs BY DATASET (never mix a
run on the demo data with a run on a public evaluation dataset in one
comparison), and must not crash when no models are trained yet.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.models.trainer import TrainingOptions, train_single_model
from src.preprocessing.pipeline import load_dataset, prepare_dataset

pytestmark = pytest.mark.gui


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class TestModelEvaluationPage:
    def test_empty_state_does_not_crash(self, app, temp_db, isolated_models_dir):
        import ui.model_evaluation as me

        page = me.create_page(session=None, db_path=temp_db)
        assert page._grouped == {}

    def test_runs_are_grouped_by_dataset_not_merged(self, app, temp_db, isolated_models_dir):
        import ui.model_evaluation as me
        from config.settings import DEMO_TRANSACTIONS_PATH, ENGINEERED_DATASET_PATH

        prepared_bank = prepare_dataset(load_dataset(DEMO_TRANSACTIONS_PATH), imbalance_method="class_weight")
        r1 = train_single_model("decision_tree", prepared_bank, "demo_transactions.csv", db_path=temp_db)
        assert r1.success

        prepared_eng = prepare_dataset(load_dataset(ENGINEERED_DATASET_PATH), imbalance_method="class_weight")
        r2 = train_single_model("decision_tree", prepared_eng, ENGINEERED_DATASET_PATH.name, db_path=temp_db)
        assert r2.success

        page = me.create_page(session=None, db_path=temp_db)
        assert set(page._grouped.keys()) == {"demo_transactions.csv", ENGINEERED_DATASET_PATH.name}
        assert page._grouped["demo_transactions.csv"]["decision_tree"].serves_live is True
        assert page._grouped[ENGINEERED_DATASET_PATH.name]["decision_tree"].serves_live is False

    def test_dataset_switch_rebuilds_the_detail_panels(self, app, temp_db, isolated_models_dir):
        import ui.model_evaluation as me
        from config.settings import DEMO_TRANSACTIONS_PATH, ENGINEERED_DATASET_PATH

        prepared_bank = prepare_dataset(load_dataset(DEMO_TRANSACTIONS_PATH), imbalance_method="class_weight")
        train_single_model("decision_tree", prepared_bank, "demo_transactions.csv", db_path=temp_db)
        prepared_eng = prepare_dataset(load_dataset(ENGINEERED_DATASET_PATH), imbalance_method="class_weight")
        train_single_model("decision_tree", prepared_eng, ENGINEERED_DATASET_PATH.name, db_path=temp_db)

        page = me.create_page(session=None, db_path=temp_db)
        for i in range(page.dataset_combo.count()):
            page.dataset_combo.setCurrentIndex(i)
            assert page._per_model_row.count() > 0

    def test_system_evaluation_section_handles_no_saved_report(self, app, temp_db, isolated_models_dir, tmp_path, monkeypatch):
        import ui.model_evaluation as me

        monkeypatch.setattr(me, "GENERATED_REPORTS_DIR", tmp_path / "does_not_exist")
        page = me.create_page(session=None, db_path=temp_db)
        assert "No system evaluation" in page.sys_eval_view.toPlainText()


class TestExternalValidationSection:
    @pytest.fixture
    def page(self, app, temp_db, isolated_models_dir):
        import ui.model_evaluation as me
        from tests.data_factories import engineered_df

        prepared = prepare_dataset(engineered_df(n=1200, seed=0), imbalance_method="class_weight")
        assert train_single_model("random_forest", prepared, "train_a.csv", db_path=temp_db).success
        return me.create_page(session=None, db_path=temp_db)

    def _run(self, app, page, path):
        from PySide6.QtCore import QCoreApplication

        page.ext_test_combo.insertItem(0, path.name, path)
        page.ext_test_combo.setCurrentIndex(0)
        page._start_external_validation()
        if page._ext_worker is not None:
            page._ext_worker.wait(60000)
        QCoreApplication.processEvents()

    def test_section_absent_when_nothing_is_trained(self, app, temp_db, isolated_models_dir):
        import ui.model_evaluation as me

        assert not hasattr(me.create_page(session=None, db_path=temp_db), "ext_run_button")

    def test_runs_and_shows_results_for_an_unseen_file(self, app, page, tmp_path):
        from tests.data_factories import engineered_df

        path = tmp_path / "unseen.csv"
        engineered_df(n=900, seed=77).to_csv(path, index=False)
        self._run(app, page, path)
        text = page.ext_view.toPlainText()
        assert "tested on unseen.csv" in text and "Random Forest" in text
        assert page.ext_run_button.isEnabled() and page.ext_status.text() == "Done."

    def test_wrong_schema_shows_error_and_reenables_button(self, app, page, tmp_path, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        from tests.data_factories import bank_df

        shown = []
        monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: shown.append(a[2]))
        path = tmp_path / "bank.csv"
        bank_df().to_csv(path, index=False)
        self._run(app, page, path)
        assert shown and "bank_transactions" in shown[0]
        assert page.ext_run_button.isEnabled()

    def test_refuses_the_training_file_itself(self, app, page, tmp_path, monkeypatch):
        from PySide6.QtWidgets import QMessageBox

        warned = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
        same = tmp_path / "train_a.csv"
        same.write_text("x")
        self._run(app, page, same)
        assert warned and page._ext_worker is None
