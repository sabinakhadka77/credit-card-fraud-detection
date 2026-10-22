"""
src/evaluation/system_evaluation.py

Evaluates the WHOLE detection system, not just the model.

Why: the risk level shown to an analyst (and the alert / auto-block that follows)
comes from `rule_score` = ML probability + a capped bonus from the behaviour /
velocity / device / location rules (src/detection/fraud_detector.py). The Model
Evaluation screen only measures the raw ML model, so on its own it says nothing
about what the system actually does. This module replays labelled transactions
through the real engine — `process_transaction()`, the same function the GUI
uses — and compares:

  * "ML model alone"        the model's own decision at its tuned threshold;
  * "System: alerts"        HIGH or CRITICAL risk (these open fraud cases);
  * "System: review+alerts" MEDIUM or above (queued for a human or alerted).

It also reports recall per fraud typology, because the interesting question is
not "is the number bigger" but "WHICH fraud does the rule engine catch that the
ML model cannot".

How it stays honest
-------------------
* Everything runs in a throw-away sandbox (temporary database + temporary
  models folder). The application's real data and models are never touched.
* The model is trained on one synthetic dataset (train_seed) and the system is
  evaluated on a DIFFERENT one (eval_seed): different customers, different
  transactions — no train/test contamination.
* Transactions are replayed in chronological order using each row's OWN
  timestamp, so every customer profile is built only from that customer's past
  (the engine never compares a transaction against itself or the future).
  NOTE: the interactive Live Monitor / Offline Simulator instead stamps rows with
  the wall-clock time of the replay (Section 22B), so its time-of-day signals
  differ from this offline evaluation.
* Metrics are reported both over all transactions and over transactions made
  AFTER the customer has enough history for a profile (cold-start rows can't be
  judged against a history that doesn't exist yet).
* Caveats that no code can remove:
    - The two decision rules use DIFFERENT operating points: the ML model flags at
      its tuned threshold, the system at fixed risk bands (HIGH >= 70%). So compare
      them by PR-AUC (threshold-free) and read precision/recall as trade-offs, not
      as "the rules made precision better".
    - The synthetic 'stealth' fraud is defined by an unfamiliar city/device, which is
      exactly what the location/device rules test for, so it is a favourable case for
      the rules. Even so, measured recall on it is low (see the table): the rules
      fire but their project-defined weights are small. The weights are not
      statistically fitted.
    - Results describe a synthetic generator's assumptions, not real bank data.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config.settings import MIN_HISTORY_FOR_PROFILE
from src.utils.logging_setup import get_logger

logger = get_logger()

RESULT_FILENAME = "system_evaluation.json"

ALERT_LEVELS = ("HIGH", "CRITICAL")
REVIEW_LEVELS = ("MEDIUM", "HIGH", "CRITICAL")


# ---------------------------------------------------------------------------
# Pure metric helpers (unit-tested on hand-made arrays)
# ---------------------------------------------------------------------------

def binary_metrics(y_true: np.ndarray, flagged: np.ndarray) -> dict:
    """Precision / recall / F1 / FPR and alert workload for a boolean 'flagged'
    decision against the true labels."""
    y_true = np.asarray(y_true).astype(bool)
    flagged = np.asarray(flagged).astype(bool)
    tp = int(np.sum(y_true & flagged))
    fp = int(np.sum(~y_true & flagged))
    fn = int(np.sum(y_true & ~flagged))
    tn = int(np.sum(~y_true & ~flagged))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    n = len(y_true)
    return {
        "precision": precision, "recall": recall, "f1": f1, "false_positive_rate": fpr,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "flagged": tp + fp, "flagged_per_1000": (1000.0 * (tp + fp) / n) if n else 0.0,
    }


def score_aucs(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Threshold-free ranking quality of a score. NaN when only one class."""
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def summarise_replay(replay: pd.DataFrame) -> dict:
    """Turn a per-transaction replay table into the comparison dict.

    Required columns: is_fraud, ml_probability, ml_flagged, rule_score,
    risk_level, prior_txns. Optional: fraud_type.
    """
    def block(df: pd.DataFrame) -> dict:
        if df.empty:
            return {"n": 0}
        y = df["is_fraud"].to_numpy()
        ml = binary_metrics(y, df["ml_flagged"].to_numpy())
        alerts = binary_metrics(y, df["risk_level"].isin(ALERT_LEVELS).to_numpy())
        review = binary_metrics(y, df["risk_level"].isin(REVIEW_LEVELS).to_numpy())
        out = {
            "n": int(len(df)),
            "n_fraud": int(y.sum()),
            "ml_alone": {**ml, **score_aucs(y, df["ml_probability"].to_numpy())},
            "system_alerts": {**alerts, **score_aucs(y, df["rule_score"].to_numpy())},
            "system_review_and_alerts": review,
        }
        if "fraud_type" in df.columns and df["is_fraud"].sum():
            per_type = {}
            for kind, grp in df[df["is_fraud"] == 1].groupby("fraud_type"):
                if not kind:
                    continue
                per_type[kind] = {
                    "n": int(len(grp)),
                    "ml_recall": float(grp["ml_flagged"].mean()),
                    "system_alert_recall": float(grp["risk_level"].isin(ALERT_LEVELS).mean()),
                    "system_review_recall": float(grp["risk_level"].isin(REVIEW_LEVELS).mean()),
                    # WHY the recall is what it is: did any rule fire, and how big
                    # was the score the model gave this kind of fraud to begin with?
                    "rules_fired_share": float((grp["rule_score"] - grp["ml_probability"] > 1e-9).mean()),
                    "mean_ml_probability": float(grp["ml_probability"].mean()),
                    "mean_rule_score": float(grp["rule_score"].mean()),
                }
            out["per_fraud_type"] = per_type
        return out

    established = replay[replay["prior_txns"] >= MIN_HISTORY_FOR_PROFILE]
    return {
        "all_transactions": block(replay),
        "established_customers": block(established),
        "min_history_for_profile": int(MIN_HISTORY_FOR_PROFILE),
    }


# ---------------------------------------------------------------------------
# Sandbox run
# ---------------------------------------------------------------------------

@dataclass
class _Sandbox:
    db_path: str
    models_dir: Path


def _redirect_model_files(models_dir: Path) -> None:
    """Point the model-path helpers at a temp folder (mirrors the test fixture
    `isolated_models_dir`) so the app's real models are never overwritten."""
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


def _snapshot_model_paths():
    import config.settings as settings
    import src.models.predictor as predictor
    import src.models.trainer as trainer

    return (
        (settings.model_path, settings.model_meta_path, settings.model_versioned_path, settings.model_versioned_meta_path),
        (trainer.model_path, trainer.model_meta_path, trainer.model_versioned_path, trainer.model_versioned_meta_path),
        predictor.model_path,
    )


def _restore_model_paths(snapshot) -> None:
    import config.settings as settings
    import src.models.predictor as predictor
    import src.models.trainer as trainer

    (s, t, p) = snapshot
    settings.model_path, settings.model_meta_path, settings.model_versioned_path, settings.model_versioned_meta_path = s
    trainer.model_path, trainer.model_meta_path, trainer.model_versioned_path, trainer.model_versioned_meta_path = t
    predictor.model_path = p
    predictor.clear_model_cache()


def run_system_evaluation(
    model_key: str = "random_forest",
    difficulty: str = "realistic",
    train_seed: int = 42,
    eval_seed: int = 2026,
    n_customers: int = 35,
    n_train: int = 1000,
    n_eval: int = 1500,
    fraud_ratio: float = 0.10,
    imbalance: str = "class_weight",
    progress=None,
) -> dict:
    """Train `model_key` on synthetic data (train_seed), then replay a DIFFERENT
    synthetic dataset (eval_seed) through the real detection engine and compare
    ML-alone with the full system. Fully sandboxed. Returns a JSON-safe dict.

    NOT SAFE INSIDE THE RUNNING GUI PROCESS: while it runs, the module-level model
    path helpers are temporarily redirected to a temp folder (and restored in a
    `finally`), so any other thread loading a model at the same time would read the
    wrong folder. Call it from a script or a test; the Model Evaluation screen runs
    scripts/run_system_evaluation.py as a SEPARATE process instead.

    `progress`, if given, is called with short status strings (used by the GUI).
    """
    import warnings

    warnings.filterwarnings("ignore")
    from scripts.generate_demo_data import run as generate_demo
    from src.database import crud
    from src.database.schema import initialize_schema
    from src.detection import fraud_detector as fd
    from src.detection.risk_classifier import get_risk_thresholds
    from src.models.trainer import TrainingOptions, train_single_model
    from src.preprocessing.pipeline import load_dataset, prepare_dataset

    def say(msg: str) -> None:
        logger.info("System evaluation: %s", msg)
        if progress:
            progress(msg)

    snapshot = _snapshot_model_paths()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            models_dir = tmp_dir / "models"
            models_dir.mkdir()
            _redirect_model_files(models_dir)
            db_path = str(tmp_dir / "system_eval.db")
            initialize_schema(db_path)

            # 1. train the live model on dataset A (customers/cards from A are irrelevant afterwards)
            say(f"Generating training data (seed {train_seed}) and training {model_key}…")
            train_csv = tmp_dir / "train.csv"
            scratch_db = str(tmp_dir / "train_customers.db")
            generate_demo(n_customers=n_customers, n_transactions=n_train, fraud_ratio=fraud_ratio,
                          seed=train_seed, db_path=scratch_db, out_path=train_csv, difficulty=difficulty)
            prepared = prepare_dataset(load_dataset(train_csv), imbalance_method=imbalance)
            trained = train_single_model(model_key, prepared, train_csv.name, db_path=db_path,
                                         options=TrainingOptions.thorough())
            if not trained.success:
                raise RuntimeError(f"Could not train {model_key} for the evaluation: {trained.error}")
            crud.set_setting("active_model", model_key, db_path=db_path)

            # 2. a DIFFERENT dataset B is what the system is evaluated on
            say(f"Generating evaluation data (seed {eval_seed}, different customers)…")
            eval_csv = tmp_dir / "eval.csv"
            generate_demo(n_customers=n_customers, n_transactions=n_eval, fraud_ratio=fraud_ratio,
                          seed=eval_seed, db_path=db_path, out_path=eval_csv, difficulty=difficulty,
                          include_fraud_type=True)
            df = pd.read_csv(eval_csv, dtype={"transaction_id": str, "customer_id": str, "card_last4": str})
            df["_ts"] = pd.to_datetime(df["transaction_time"])
            df = df.sort_values("_ts", kind="stable").reset_index(drop=True)

            card_ids: dict[tuple[str, str], str] = {}
            for cid in df["customer_id"].unique():
                for card in crud.list_cards_for_customer(cid, db_path=db_path):
                    card_ids[(cid, str(card["last_four_digits"]))] = card["card_id"]

            # 3. replay chronologically through the REAL engine
            say(f"Replaying {len(df):,} transactions through the detection engine…")
            thresholds = get_risk_thresholds(db_path=db_path)
            prior = {}
            records = []
            for i, row in df.iterrows():
                cid = row["customer_id"]
                result = fd.process_transaction(
                    customer_id=cid,
                    card_id=card_ids[(cid, str(row["card_last4"]))],
                    amount=row["amount"],
                    transaction_time=row["transaction_time"],
                    merchant=row["merchant"],
                    merchant_category=row["merchant_category"],
                    location=row["location"],
                    transaction_type=row["transaction_type"],
                    device=row["device"],
                    transaction_id=row["transaction_id"],
                    model_key=model_key,
                    thresholds=thresholds,
                    db_path=db_path,
                )
                records.append({
                    "is_fraud": int(row["is_fraud"]),
                    "fraud_type": row.get("fraud_type", "") if isinstance(row.get("fraud_type", ""), str) else "",
                    "ml_probability": result.fraud_probability,
                    "ml_flagged": bool(result.prediction),
                    "rule_score": result.rule_score,
                    "risk_level": result.risk_level,
                    "prior_txns": prior.get(cid, 0),
                })
                prior[cid] = prior.get(cid, 0) + 1
                if progress and (i + 1) % 250 == 0:
                    say(f"Replayed {i + 1:,} / {len(df):,} transactions…")

            replay = pd.DataFrame(records)
            summary = summarise_replay(replay)
    finally:
        _restore_model_paths(snapshot)

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model": model_key,
        "difficulty": difficulty,
        "train": {"seed": train_seed, "transactions": n_train},
        "evaluation": {"seed": eval_seed, "transactions": n_eval, "customers": n_customers},
        "model_threshold": float(trained.threshold),
        "imbalance_method": imbalance,
        **summary,
    }


# ---------------------------------------------------------------------------
# Persistence + presentation
# ---------------------------------------------------------------------------

def save_result(result: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / RESULT_FILENAME
    path.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    return path


def load_result(directory: Path) -> Optional[dict]:
    path = directory / RESULT_FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def to_markdown(result: dict) -> str:
    def row(label: str, m: dict) -> str:
        auc = m.get("pr_auc")
        auc_txt = f"{auc:.3f}" if isinstance(auc, float) and auc == auc else "-"
        return (f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                f"{m['false_positive_rate']:.3f} | {m['flagged_per_1000']:.0f} | {auc_txt} |")

    ev = result["evaluation"]
    lines = [
        "### System evaluation: ML model alone vs full system (ML + rule engine)",
        "",
        f"Model: **{result['model']}** (tuned threshold {result['model_threshold']:.3f}), trained on synthetic data "
        f"(seed {result['train']['seed']}, {result['train']['transactions']:,} rows) and evaluated on a DIFFERENT synthetic "
        f"dataset (seed {ev['seed']}, {ev['transactions']:,} transactions, {ev['customers']} customers), difficulty "
        f"*{result['difficulty']}*, replayed in time order through the real detection engine. Generated {result['generated_at']}.",
        "",
        "Note: the three decision rules use different operating points (the model's tuned threshold vs the system's fixed risk "
        "bands), so compare them by **PR-AUC**; precision and recall are trade-offs, not a like-for-like win.",
    ]
    for key, title in (("established_customers", f"Customers with a usable history (>= {result['min_history_for_profile']} earlier transactions)"),
                       ("all_transactions", "All transactions (includes each customer's first few, before any profile exists)")):
        b = result[key]
        if not b.get("n"):
            continue
        lines += [
            "", f"**{title}** — {b['n']:,} transactions, {b['n_fraud']} fraud", "",
            "| Decision rule | Precision | Recall | F1 | False-positive rate | Flagged per 1,000 | PR-AUC |",
            "|---|---|---|---|---|---|---|",
            row("ML model alone", b["ml_alone"]),
            row("System: alerts (HIGH/CRITICAL)", b["system_alerts"]),
            row("System: review + alerts (MEDIUM+)", b["system_review_and_alerts"]),
        ]
        if b.get("per_fraud_type"):
            lines += ["", "Recall by fraud typology (and why):", "",
                      "| Typology | Cases | ML alone | System alerts | System review+alerts | Rules fired | Mean ML score | Mean system score |",
                      "|---|---|---|---|---|---|---|---|"]
            for kind, t in sorted(b["per_fraud_type"].items()):
                lines.append(
                    f"| {kind} | {t['n']} | {t['ml_recall']:.2f} | {t['system_alert_recall']:.2f} | {t['system_review_recall']:.2f} | "
                    f"{t.get('rules_fired_share', float('nan')):.2f} | {t.get('mean_ml_probability', float('nan')):.2f} | "
                    f"{t.get('mean_rule_score', float('nan')):.2f} |")
    return "\n".join(lines) + "\n"
