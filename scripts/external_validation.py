"""
scripts/external_validation.py

Test trained models on a dataset they have NEVER seen (external validation) and
write a Markdown + JSON report to reports/generated/.

Two modes
---------
1. Sandbox (default) — trains the three models on --train inside a throw-away
   temp folder/database (same trick as scripts/benchmark_models.py: your real
   database, models and active model are never touched), then scores each on
   --test:

       python scripts/external_validation.py
       python scripts/external_validation.py --train synthetic --test path/to/other.csv
       python scripts/external_validation.py --fast          # single split, no CV/calibration

2. Saved models — scores the models you already trained from the Model Training
   screen (latest run per model for that training dataset). Nothing is trained:

       python scripts/external_validation.py --use-saved --train synthetic

--train accepts: demo | synthetic | weak | <path to csv>.
--test  accepts: external | <path to csv>.  The test file must have the SAME
column layout (schema) as the training file; otherwise it is refused with a
clear message instead of being mis-scored.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EXTERNAL_VALIDATION_DATASET_PATH, GENERATED_REPORTS_DIR  # noqa: E402
from scripts.benchmark_models import NAMED_DATASETS, _redirect_model_files  # noqa: E402

NAMED_TEST_DATASETS = {"external": EXTERNAL_VALIDATION_DATASET_PATH}


def _resolve(name: str, named: dict) -> Path:
    return named.get(name) or Path(name)


def run_sandbox(train_path: Path, test_path: Path, imbalance: str, fast: bool, folds: int) -> list:
    import warnings

    warnings.filterwarnings("ignore")
    from src.database.schema import initialize_schema
    from src.evaluation.external_validation import evaluate_saved_model
    from src.models.trainer import MODEL_FACTORIES, TrainingOptions, train_models
    from src.preprocessing.pipeline import load_dataset, prepare_dataset

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "models").mkdir()
        _redirect_model_files(tmp_dir / "models")
        db_path = str(tmp_dir / "external_validation.db")
        initialize_schema(db_path)

        prepared = prepare_dataset(load_dataset(train_path), imbalance_method=imbalance)
        options = TrainingOptions() if fast else TrainingOptions.thorough()
        options.cv_folds = folds
        trained = train_models(list(MODEL_FACTORIES), prepared, train_path.name, db_path=db_path, options=options)

        results = []
        for run in trained:
            if not run.success:
                print(f"  ! {run.model_name} failed to train: {run.error}")
                continue
            results.append(evaluate_saved_model(
                run.model_name, run.version, test_path,
                trained_on=train_path.name, training_metrics=run.metrics.as_dict(),
            ))
        return results


def run_saved(train_name: str, test_path: Path) -> list:
    import warnings

    warnings.filterwarnings("ignore")
    from src.evaluation.external_validation import evaluate_saved_runs
    from src.evaluation.saved_runs import load_saved_runs

    grouped = load_saved_runs()
    runs = grouped.get(train_name)
    if not runs:
        known = ", ".join(sorted(grouped)) or "none — train models first"
        raise SystemExit(f"No saved models were trained on '{train_name}'. Datasets with saved models: {known}")
    return evaluate_saved_runs(runs, test_path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", default="synthetic", help="demo | synthetic | weak | path to csv (default: synthetic)")
    p.add_argument("--test", default="external", help="external | path to csv (default: external)")
    p.add_argument("--use-saved", action="store_true", help="score already-trained models instead of training in a sandbox")
    p.add_argument("--imbalance", default="class_weight", choices=["smote", "class_weight", "none"])
    p.add_argument("--fast", action="store_true", help="single split, no cross-validation/calibration")
    p.add_argument("--folds", type=int, default=5)
    args = p.parse_args()

    train_path = _resolve(args.train, NAMED_DATASETS)
    test_path = _resolve(args.test, NAMED_TEST_DATASETS)
    if not test_path.exists():
        raise SystemExit(f"Test dataset not found: {test_path}")
    if train_path.resolve() == test_path.resolve():
        raise SystemExit("--train and --test are the same file; that is not an external validation.")

    from src.evaluation.external_validation import ExternalSchemaMismatchError

    try:
        if args.use_saved:
            results, mode = run_saved(train_path.name, test_path), "saved models"
        else:
            if not train_path.exists():
                raise SystemExit(f"Training dataset not found: {train_path}")
            results = run_sandbox(train_path, test_path, args.imbalance, args.fast, args.folds)
            mode = "sandbox-trained, " + ("fast" if args.fast else f"thorough ({args.folds}-fold CV + calibration)")
    except ExternalSchemaMismatchError as exc:
        raise SystemExit(f"Refused: {exc}")

    if not results:
        raise SystemExit("No model could be evaluated.")

    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"external_validation_{Path(results[0].trained_on).stem}_on_{test_path.stem}"
    (GENERATED_REPORTS_DIR / f"{stem}.json").write_text(
        json.dumps({"mode": mode, "results": [r.as_dict() for r in results]}, indent=2, default=float))
    from src.evaluation.external_validation import results_to_markdown
    md = results_to_markdown(results, mode)
    (GENERATED_REPORTS_DIR / f"{stem}.md").write_text(md)
    print(md)
    print(f"Saved: reports/generated/{stem}.md / .json")


if __name__ == "__main__":
    main()
