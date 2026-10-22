"""
tests/conftest.py

Shared pytest fixtures. Every test that needs a database uses `temp_db`,
which creates a fresh temp-file SQLite database with the full schema
applied and deletes it afterward — tests never touch
database/fraud_detection.db (Section 38).
"""

import sys
from pathlib import Path

# Make the project root importable when pytest is run from the project root
# (e.g. `pytest tests/ -v`), without needing an installed package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.database.schema import initialize_schema


@pytest.fixture
def temp_db(tmp_path) -> str:
    """A fresh, schema-initialized SQLite database file for a single test."""
    db_path = tmp_path / "test_fraud_detection.db"
    initialize_schema(str(db_path))
    return str(db_path)


@pytest.fixture
def isolated_models_dir(tmp_path, monkeypatch):
    """Redirect every model path helper (settings, trainer, predictor) to a
    temp dir and clear the predictor cache, so tests never read or write the
    real models/ folder. Test files that define their own fixture with this
    name keep using theirs."""
    import config.settings as settings
    import src.evaluation.saved_runs as saved_runs_module
    import src.models.predictor as predictor_module
    import src.models.trainer as trainer_module
    import src.reports.report_generator as report_generator_module

    models_dir = tmp_path / "models"
    models_dir.mkdir()

    def model_path(key):
        return models_dir / f"{key}.pkl"

    def meta_path(key):
        return models_dir / f"{key}_meta.json"

    def versioned_path(key, version):
        return models_dir / f"{key}_v{version}.pkl"

    def versioned_meta_path(key, version):
        return models_dir / f"{key}_v{version}_meta.json"

    # Every module below imports these helpers BY NAME at module load time
    # (`from config.settings import model_path`), which binds its own local
    # reference — patching config.settings itself would not reach that
    # reference, so each importing module must be patched directly too.
    # If a new module starts reading trained-model files by importing one of
    # these helpers, add it here as well, or its tests will silently read/write
    # the real models/ folder (or, as happened once, the previous test's temp
    # folder) instead of this fixture's sandbox.
    for module in (settings, trainer_module, saved_runs_module, report_generator_module):
        monkeypatch.setattr(module, "model_path", model_path, raising=False)
        monkeypatch.setattr(module, "model_meta_path", meta_path, raising=False)
        monkeypatch.setattr(module, "model_versioned_path", versioned_path, raising=False)
        monkeypatch.setattr(module, "model_versioned_meta_path", versioned_meta_path, raising=False)
    monkeypatch.setattr(predictor_module, "model_path", model_path)
    predictor_module.clear_model_cache()
    yield models_dir
    predictor_module.clear_model_cache()
