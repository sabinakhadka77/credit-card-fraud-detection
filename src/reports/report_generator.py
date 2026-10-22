"""
src/reports/report_generator.py

Section 32 (Report Generation). Every number here comes straight from
`crud`/`model_meta_path()` — nothing is fabricated (Section 42). Reports
are written under `reports/generated/` (config.settings.GENERATED_REPORTS_DIR),
timestamped so successive runs never collide, and the caller (ui/reports.py)
gets the resulting Path back to present to the user.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config.settings import GENERATED_REPORTS_DIR, IMPLEMENTED_MODELS, model_meta_path
from src.database import crud
from src.evaluation.metrics import ClassificationMetrics
from src.evaluation.model_comparison import build_comparison_table, select_best_model
from src.utils.formatting import format_currency

DbPath = Optional[object]


def _timestamped_path(prefix: str, ext: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return GENERATED_REPORTS_DIR / f"{prefix}_{ts}.{ext}"


# ---------------------------------------------------------------------------
# Transaction Report (Section 32)
# ---------------------------------------------------------------------------

def generate_transaction_report_csv(
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    customer_id: Optional[str] = None,
    db_path: DbPath = None,
) -> Path:
    """Date range, customer, transaction id, amount, merchant, prediction,
    risk — one row per transaction, real data only."""
    txns = crud.list_transactions(
        customer_id=customer_id, date_from=date_from, date_to=date_to,
        limit=1_000_000, db_path=db_path,
    )
    rows = []
    for t in txns:
        customer = crud.get_customer(t["customer_id"], db_path=db_path)
        rows.append({
            "transaction_id": t["transaction_id"],
            "customer_name": customer["full_name"] if customer else t["customer_id"],
            "transaction_time": t["transaction_time"],
            "amount": t["amount"],
            "merchant": t.get("merchant", ""),
            "merchant_category": t.get("merchant_category", ""),
            "risk_level": t.get("risk_level") or "",
            "fraud_probability": t.get("fraud_probability"),
            "status": t["status"],
        })

    df = pd.DataFrame(rows)
    path = _timestamped_path("transaction_report", "csv")
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Fraud Report (Section 32)
# ---------------------------------------------------------------------------

def generate_fraud_report_csv(db_path: DbPath = None) -> Path:
    """Summary block (total transactions, fraud count, fraud rate,
    high-risk count, fraud case count) followed by the full fraud case
    list — all computed live from the database."""
    total = crud.count_transactions(db_path=db_path)
    fraud_count = crud.count_fraud_detected_transactions(db_path=db_path)
    rate = crud.fraud_rate(db_path=db_path)
    high_risk = crud.count_high_risk_transactions(db_path=db_path)
    cases = crud.list_fraud_cases(db_path=db_path)

    path = _timestamped_path("fraud_report", "csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("Fraud Detection Summary Report\n")
        f.write(f"Generated,{datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write("Metric,Value\n")
        f.write(f"Total Transactions,{total}\n")
        f.write(f"Fraud Detected,{fraud_count}\n")
        f.write(f"Fraud Rate,{rate * 100:.2f}%\n")
        f.write(f"High-Risk Transactions,{high_risk}\n")
        f.write(f"Fraud Cases,{len(cases)}\n\n")

    cases_rows = []
    for c in cases:
        customer = crud.get_customer(c["customer_id"], db_path=db_path)
        txn = crud.get_transaction(c["transaction_id"], db_path=db_path)
        cases_rows.append({
            "case_id": c["case_id"],
            "customer_name": customer["full_name"] if customer else c["customer_id"],
            "transaction_id": c["transaction_id"],
            "amount": txn["amount"] if txn else None,
            "risk_level": c["risk_level"],
            "fraud_probability": c["fraud_probability"],
            "status": c["status"],
            "created_at": c["created_at"],
        })
    df = pd.DataFrame(cases_rows)
    df.to_csv(path, mode="a", index=False)
    return path


# ---------------------------------------------------------------------------
# Model Evaluation Report (Section 32) — PDF via reportlab
# ---------------------------------------------------------------------------

def _load_trained_metrics() -> dict[str, ClassificationMetrics]:
    results = {}
    for key in IMPLEMENTED_MODELS:
        meta_path = model_meta_path(key)
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        results[key] = ClassificationMetrics(**meta["metrics"])
    return results


def generate_model_evaluation_report_pdf() -> Path:
    results = _load_trained_metrics()
    path = _timestamped_path("model_evaluation_report", "pdf")

    doc = SimpleDocTemplate(str(path), pagesize=letter)
    styles = getSampleStyleSheet()
    story = [Paragraph("Model Evaluation Report", styles["Title"]), Spacer(1, 12)]
    story.append(Paragraph(
        "Credit Card Fraud Detection System — academic prototype. All metrics below are "
        "computed from actual model predictions on a held-out test set, never fabricated.",
        styles["Normal"],
    ))
    story.append(Spacer(1, 16))

    if not results:
        story.append(Paragraph("No trained models found. Train at least one model first.", styles["Normal"]))
        doc.build(story)
        return path

    comparison_df = build_comparison_table(results)
    table_data = [["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]]
    for rec in comparison_df.to_dict("records"):
        table_data.append([
            IMPLEMENTED_MODELS.get(rec["model_name"], rec["model_name"]),
            f"{rec['accuracy']:.4f}", f"{rec['precision']:.4f}", f"{rec['recall']:.4f}",
            f"{rec['f1_score']:.4f}", f"{rec['roc_auc']:.4f}", f"{rec['pr_auc']:.4f}",
        ])

    table = Table(table_data, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B3A6B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F6F9")]),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)
    story.append(Spacer(1, 16))

    best_key = select_best_model(results)
    best_name = IMPLEMENTED_MODELS.get(best_key, best_key)
    story.append(Paragraph(
        f"<b>{best_name}</b> was selected as the best-performing model, ranked by F1-score "
        "(with PR-AUC, ROC-AUC, recall, and precision as tie-breakers) rather than accuracy alone, "
        "since accuracy is a misleading metric for this imbalanced fraud-detection problem.",
        styles["Normal"],
    ))

    doc.build(story)
    return path
