"""
scripts/benchmark_models.py

Reproducible model comparison for the project report. Trains Logistic
Regression, Decision Tree and Random Forest on a chosen dataset through the
SAME code path the Model Training screen uses (src.models.trainer), then writes
the results as Markdown + JSON.

Everything runs in a throw-away sandbox: a temporary database and a temporary
models/ folder. Your real database, trained models and active model are never
touched.

What "thorough" means (see src/models/trainer.py::TrainingOptions):
  * stratified k-fold cross-validation on the TRAINING split (mean +/- std)
  * optional randomized hyperparameter search (scored on PR-AUC)
  * probability calibration fitted on out-of-fold predictions
  * a decision threshold chosen from out-of-fold predictions (never the test set)
  * the untouched test set is evaluated exactly once, at the end

Usage:
    python scripts/benchmark_models.py --dataset demo
    python scripts/benchmark_models.py --dataset synthetic --imbalance class_weight
    python scripts/benchmark_models.py --dataset weak --fast
    python scripts/benchmark_models.py --dataset synthetic --tune        # slower
    python scripts/benchmark_models.py --dataset path/to/creditcard.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    DEMO_TRANSACTIONS_PATH,
    ENGINEERED_DATASET_PATH,
    IMPLEMENTED_MODELS,
    SYNTHETIC_ENGINEERED_DATASET_PATH,
)

NAMED_DATASETS = {
    "demo": DEMO_TRANSACTIONS_PATH,
    "synthetic": SYNTHETIC_ENGINEERED_DATASET_PATH,
    "weak": ENGINEERED_DATASET_PATH,
}
REPORT_DIR = PROJECT_ROOT / "reports" / "generated"


def _redirect_model_files(models_dir: Path) -> None:
    """Point every model-path helper at a temp folder (same trick as the test
    fixture `isolated_models_dir`) so benchmarking can never overwrite the
    models the application is actually serving."""
    import config.settings as settings
    import src.models.predictor as predictor
    import src.models.trainer as trainer

    def model_path(key):
        return models_dir / f"{key}.pkl"

    def meta_path(key):
        return models_dir / f"{key}_meta.json"

    def versioned(key, version):
        return models_dir / f"{key}_v{version}.pkl"

    def versioned_meta(key, version):
        return models_dir / f"{key}_v{version}_meta.json"

    for module in (settings, trainer):
        module.model_path, module.model_meta_path = model_path, meta_path
        module.model_versioned_path, module.model_versioned_meta_path = versioned, versioned_meta
    predictor.model_path = model_path
    predictor.clear_model_cache()


def run_benchmark(dataset_path: Path, imbalance: str, tune: bool, fast: bool, folds: int, test_size: float) -> dict:
    import warnings

    warnings.filterwarnings("ignore")
    from src.database.schema import initialize_schema
    from src.models.trainer import DISPLAY_NAMES, MODEL_FACTORIES, TrainingOptions, train_models
    from src.preprocessing.pipeline import load_dataset, prepare_dataset

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "models").mkdir()
        _redirect_model_files(tmp_dir / "models")
        db_path = str(tmp_dir / "benchmark.db")
        initialize_schema(db_path)

        df = load_dataset(dataset_path)
        prepared = prepare_dataset(df, test_size=test_size, imbalance_method=imbalance)
        options = TrainingOptions() if fast else TrainingOptions.thorough(tune=tune)
        options.cv_folds = folds

        results = train_models(list(MODEL_FACTORIES), prepared, dataset_path.name, db_path=db_path, options=options)

    rows = []
    for r in results:
        if not r.success:
            rows.append({"model": DISPLAY_NAMES.get(r.model_name, r.model_name), "error": r.error})
            continue
        m, d = r.metrics, r.metrics_at_default_threshold
        cv = (r.cross_validation or {}).get("metrics", {})
        rows.append({
            "model": DISPLAY_NAMES[r.model_name],
            "threshold": r.threshold,
            "precision": m.precision, "recall": m.recall, "f1": m.f1_score,
            "roc_auc": m.roc_auc, "pr_auc": m.pr_auc, "brier": m.brier_score,
            "f1_at_0.5": d.f1_score if d else None,
            "tp": m.true_positives, "fp": m.false_positives, "fn": m.false_negatives, "tn": m.true_negatives,
            "cv_f1": cv.get("f1"), "cv_pr_auc": cv.get("pr_auc"), "cv_roc_auc": cv.get("roc_auc"),
            "cv_folds": (r.cross_validation or {}).get("n_splits"),
            "best_params": r.best_params,
            "calibration": r.calibration,
            "train_seconds": r.training_duration,
        })

    n_test_fraud = int(prepared.y_test.sum())
    return {
        "dataset": dataset_path.name,
        "schema": prepared.schema,
        "rows": int(len(df)),
        "fraud_rate_pct": round(float(df[{"bank_transactions": "is_fraud", "creditcard": "Class"}.get(prepared.schema, "Is_Fraud")].mean()) * 100, 3),
        "test_rows": int(len(prepared.y_test)),
        "test_fraud": n_test_fraud,
        "imbalance_method": imbalance,
        "mode": "fast (single split)" if fast else ("thorough + tuning" if tune else "thorough"),
        "cv_folds": folds,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "results": rows,
    }


def to_markdown(b: dict) -> str:
    def pm(x, digits=3):
        return "-" if not x else f"{x['mean']:.{digits}f} ± {x['std']:.{digits}f}"

    lines = [
        f"### {b['dataset']}  ({b['schema']} schema)",
        "",
        f"{b['rows']:,} rows, {b['fraud_rate_pct']}% fraud. Test split: {b['test_rows']:,} rows "
        f"containing **{b['test_fraud']} fraud cases**. Imbalance handling: {b['imbalance_method']}. "
        f"Mode: {b['mode']}. Generated {b['generated_at']}.",
        "",
        "Test-set results at each model's tuned decision threshold "
        "(threshold chosen from out-of-fold training predictions, never from the test set):",
        "",
        "| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | TP | FP | FN |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in b["results"]:
        if "error" in r:
            lines.append(f"| {r['model']} | failed: {r['error']} |")
            continue
        lines.append(
            f"| {r['model']} | {r['threshold']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
            f"{r['roc_auc']:.3f} | {r['pr_auc']:.3f} | {r['brier']:.4f} | {r['tp']} | {r['fp']} | {r['fn']} |"
        )
    if any(r.get("cv_f1") for r in b["results"]):
        lines += [
            "",
            f"Cross-validation on the training split ({b['cv_folds']}-fold, mean ± std across folds):",
            "",
            "| Model | CV F1 (at 0.5) | CV PR-AUC | CV ROC-AUC | F1 on test at 0.5 |",
            "|---|---|---|---|---|",
        ]
        for r in b["results"]:
            if "error" in r:
                continue
            f05 = f"{r['f1_at_0.5']:.3f}" if r.get("f1_at_0.5") is not None else "-"
            lines.append(f"| {r['model']} | {pm(r['cv_f1'])} | {pm(r['cv_pr_auc'])} | {pm(r['cv_roc_auc'])} | {f05} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible model benchmark (sandboxed).")
    parser.add_argument("--dataset", default="demo",
                        help=f"one of {sorted(NAMED_DATASETS)} or a path to a CSV file (default: demo)")
    parser.add_argument("--imbalance", choices=["smote", "class_weight", "none"], default="class_weight")
    parser.add_argument("--tune", action="store_true", help="also run randomized hyperparameter search (slower)")
    parser.add_argument("--fast", action="store_true", help="single split, no CV/calibration/threshold tuning")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--no-save", action="store_true", help="print only; do not write reports/generated/")
    args = parser.parse_args()

    path = NAMED_DATASETS.get(args.dataset, Path(args.dataset))
    if not path.exists():
        sys.exit(f"Dataset not found: {path}")

    bench = run_benchmark(path, args.imbalance, args.tune, args.fast, args.folds, args.test_size)
    md = to_markdown(bench)
    print(md)

    if not args.no_save:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        stem = f"benchmark_{Path(path).stem}_{args.imbalance}"
        (REPORT_DIR / f"{stem}.md").write_text(md, encoding="utf-8")
        (REPORT_DIR / f"{stem}.json").write_text(json.dumps(bench, indent=2, default=float), encoding="utf-8")
        print(f"Saved: reports/generated/{stem}.md and .json")


if __name__ == "__main__":
    main()
