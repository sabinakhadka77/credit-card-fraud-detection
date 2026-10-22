"""
scripts/run_system_evaluation.py

Runs the ML-vs-full-system evaluation (src/evaluation/system_evaluation.py) and
saves reports/generated/system_evaluation.json + .md, which the Model Evaluation
screen displays. Sandboxed: uses a temporary database and models folder, so your
real data and trained models are never touched.

The Model Evaluation screen starts this script as a separate process (never
in-process), because the evaluation temporarily redirects model file paths.

Usage:
    python scripts/run_system_evaluation.py
    python scripts/run_system_evaluation.py --model decision_tree --difficulty hard
    python scripts/run_system_evaluation.py --eval-transactions 3000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import GENERATED_REPORTS_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the ML model alone vs the full detection system.")
    parser.add_argument("--model", default="random_forest", choices=["logistic_regression", "decision_tree", "random_forest"])
    parser.add_argument("--difficulty", default="realistic", choices=["easy", "realistic", "hard"])
    parser.add_argument("--customers", type=int, default=35)
    parser.add_argument("--train-transactions", type=int, default=1000)
    parser.add_argument("--eval-transactions", type=int, default=1500)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--imbalance", default="class_weight", choices=["smote", "class_weight", "none"])
    args = parser.parse_args()

    from src.evaluation.system_evaluation import run_system_evaluation, save_result, to_markdown

    def progress(message: str) -> None:
        print(message, flush=True)

    result = run_system_evaluation(
        model_key=args.model, difficulty=args.difficulty, train_seed=args.train_seed, eval_seed=args.eval_seed,
        n_customers=args.customers, n_train=args.train_transactions, n_eval=args.eval_transactions,
        imbalance=args.imbalance, progress=progress,
    )
    json_path = save_result(result, GENERATED_REPORTS_DIR)
    md_path = GENERATED_REPORTS_DIR / "system_evaluation.md"
    md_path.write_text(to_markdown(result), encoding="utf-8")
    print(f"Saved {json_path} and {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
