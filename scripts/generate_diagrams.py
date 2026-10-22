"""
scripts/generate_diagrams.py

Section 45A — generates the five formal diagrams required for the BIT
report: ER diagram, system architecture diagram, use-case diagram, a
level-0/1 DFD for the fraud detection pipeline, and a sequence diagram for
the manual-transaction flow. Written as a script (not drawn once and
thrown away) so the diagrams can be regenerated if the schema or pipeline
ever changes — they are derived from the same table/column names actually
used in src/database/schema.py, not redrawn from memory.

Run with:
    python scripts/generate_diagrams.py

Requires `graphviz` (the Python package AND the `dot` binary on PATH) for
the ER/architecture/use-case/DFD diagrams, and matplotlib (already a
project dependency) for the sequence diagram, which needs UML lifelines
graphviz doesn't draw natively.

Output: assets/diagrams/*.png, referenced from README.md.
"""

from __future__ import annotations

from pathlib import Path

import graphviz
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "diagrams"

NAVY = "#1B3A6B"
NAVY_DARK = "#122A50"
LIGHT = "#EAF0FA"
BORDER = "#4A6491"
DANGER = "#C62828"
ACCENT = "#2E7D32"


def _base_digraph(name: str, rankdir: str = "LR") -> graphviz.Digraph:
    g = graphviz.Digraph(name, format="png")
    g.attr(rankdir=rankdir, bgcolor="white", fontname="Helvetica", pad="0.3", nodesep="0.4", ranksep="0.6")
    g.attr("node", fontname="Helvetica", fontsize="10")
    g.attr("edge", fontname="Helvetica", fontsize="9", color=BORDER)
    return g


# ---------------------------------------------------------------------------
# 1. Entity-Relationship diagram (Section 10 schema)
# ---------------------------------------------------------------------------

def build_er_diagram() -> graphviz.Digraph:
    g = _base_digraph("er_diagram", rankdir="LR")

    def entity(name: str, pk: str, cols: list[str]) -> str:
        rows = "".join(f'<TR><TD ALIGN="LEFT">{c}</TD></TR>' for c in cols)
        label = (
            f'<<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="4" BGCOLOR="white">'
            f'<TR><TD BGCOLOR="{NAVY}"><FONT COLOR="white"><B>{name}</B></FONT></TD></TR>'
            f'<TR><TD ALIGN="LEFT"><B><U>{pk}</U></B></TD></TR>'
            f"{rows}"
            f"</TABLE>>"
        )
        g.node(name, label=label, shape="plain")
        return name

    entity("users", "id (PK)", ["username", "password_hash", "role", "customer_id (FK)", "status"])
    entity("customers", "customer_id (PK)", ["full_name", "email", "phone", "account_number_masked", "status"])
    entity("cards", "card_id (PK)", ["customer_id (FK)", "last_four_digits", "card_type", "status"])
    entity("transactions", "transaction_id (PK)", ["customer_id (FK)", "card_id (FK)", "amount", "transaction_time", "status"])
    entity("fraud_predictions", "prediction_id (PK)", ["transaction_id (FK)", "model_name", "fraud_probability", "risk_level"])
    entity("fraud_cases", "case_id (PK)", ["transaction_id (FK)", "customer_id (FK)", "risk_level", "status"])
    entity("fraud_case_notes", "note_id (PK)", ["case_id (FK)", "investigator_username", "note_text", "created_at"])
    entity("model_training_runs", "training_id (PK)", ["model_name", "dataset_name", "accuracy", "f1_score"])
    entity("app_settings", "setting_key (PK)", ["setting_value", "updated_at"])

    g.edge("customers", "users", label="1 : 0..1", dir="none")
    g.edge("customers", "cards", label="1 : N", dir="none")
    g.edge("customers", "transactions", label="1 : N", dir="none")
    g.edge("cards", "transactions", label="1 : N", dir="none")
    g.edge("transactions", "fraud_predictions", label="1 : N", dir="none")
    g.edge("transactions", "fraud_cases", label="1 : 0..1", dir="none")
    g.edge("customers", "fraud_cases", label="1 : N", dir="none")
    g.edge("fraud_cases", "fraud_case_notes", label="1 : N", dir="none")

    return g


# ---------------------------------------------------------------------------
# 2. System architecture diagram (Section 1, formalized)
# ---------------------------------------------------------------------------

def build_architecture_diagram() -> graphviz.Digraph:
    g = _base_digraph("architecture_diagram", rankdir="TB")
    g.attr("node", shape="box", style="filled,rounded", fillcolor=LIGHT, color=BORDER, penwidth="1.2")

    with g.subgraph(name="cluster_gui") as c:
        c.attr(label="Presentation Layer (PySide6)", style="rounded", color=BORDER, fontname="Helvetica", fontsize="11")
        c.node("gui", "Login • Dashboard • Customers • Cards • Transactions\nLive Monitor • Fraud Alerts • Investigation\nModel Training/Evaluation • Reports • Settings")

    with g.subgraph(name="cluster_session") as c:
        c.attr(label="Session Layer", style="rounded", color=BORDER, fontname="Helvetica", fontsize="11")
        c.node("session", "SessionManager\n(role-based access enforcement)")

    with g.subgraph(name="cluster_logic") as c:
        c.attr(label="Business Logic Layer", style="rounded", color=BORDER, fontname="Helvetica", fontsize="11")
        c.node("detector", "fraud_detector\n(central detection engine)")
        c.node("risk", "risk_classifier")
        c.node("investigation", "investigation\n(case status workflow)")
        c.node("simulator", "simulator_worker\n(QThread)")

    with g.subgraph(name="cluster_ml") as c:
        c.attr(label="Machine Learning Layer", style="rounded", color=BORDER, fontname="Helvetica", fontsize="11")
        c.node("trainer", "trainer\n(LR / DT / RF)")
        c.node("predictor", "predictor\n(model + preprocessing bundle)")

    with g.subgraph(name="cluster_data") as c:
        c.attr(label="Data Layer", style="rounded", color=BORDER, fontname="Helvetica", fontsize="11")
        c.node("crud", "crud (parameterized SQL)")
        c.node("db", "SQLite\nfraud_detection.db", shape="cylinder", fillcolor="white")

    with g.subgraph(name="cluster_sources") as c:
        c.attr(label="Data Sources", style="rounded", color=BORDER, fontname="Helvetica", fontsize="11")
        c.node("creditcard", "creditcard.csv\n(public ML dataset)", shape="note", fillcolor="white")
        c.node("demo_csv", "demo_transactions.csv\n(1,000 sample rows)", shape="note", fillcolor="white")

    g.edge("gui", "session")
    g.edge("session", "detector")
    g.edge("session", "investigation")
    g.edge("gui", "simulator")
    g.edge("simulator", "detector")
    g.edge("detector", "risk")
    g.edge("detector", "predictor")
    g.edge("investigation", "crud")
    g.edge("detector", "crud")
    g.edge("trainer", "predictor", style="dashed", label="saves model + meta.json")
    g.edge("crud", "db")
    g.edge("creditcard", "trainer", label="training/eval only")
    g.edge("demo_csv", "trainer", label="training (live-usable)")
    g.edge("demo_csv", "simulator", label="replay")

    return g


# ---------------------------------------------------------------------------
# 3. Use-case diagram (Section 9: Admin vs Customer)
# ---------------------------------------------------------------------------

def build_use_case_diagram() -> graphviz.Digraph:
    g = _base_digraph("use_case_diagram", rankdir="LR")
    g.attr("node", shape="ellipse", style="filled", fillcolor=LIGHT, color=BORDER)

    g.node("admin", "Admin /\nBank Officer", shape="box", style="filled,rounded", fillcolor="white")
    g.node("customer", "Customer", shape="box", style="filled,rounded", fillcolor="white")

    admin_cases = [
        "Manage Customers", "Manage Cards", "Monitor Transactions",
        "Run Offline Simulation", "Investigate Fraud Cases",
        "Train ML Models", "Evaluate Models", "Generate Reports",
        "Configure Settings", "View All Fraud Alerts",
    ]
    shared_cases = ["Login / Logout", "View Own Transactions", "View Own Fraud Alerts"]
    customer_cases = ["View Own Profile & Cards"]

    for case in admin_cases:
        g.node(case, case)
        g.edge("admin", case)
    for case in shared_cases:
        g.node(case, case)
        g.edge("admin", case)
        g.edge("customer", case)
    for case in customer_cases:
        g.node(case, case)
        g.edge("customer", case)

    return g


# ---------------------------------------------------------------------------
# 4. Data Flow Diagram — level 0/1 for the fraud detection pipeline (Section 20)
# ---------------------------------------------------------------------------

def build_dfd_diagram() -> graphviz.Digraph:
    g = _base_digraph("dfd_diagram", rankdir="LR")

    def process(name: str, label: str) -> None:
        g.node(name, label, shape="ellipse", style="filled", fillcolor=LIGHT, color=BORDER)

    def store(name: str, label: str) -> None:
        g.node(name, label, shape="box", style="filled", fillcolor="white", color=BORDER)

    def entity(name: str, label: str) -> None:
        g.node(name, label, shape="box", style="filled,bold", fillcolor=NAVY, fontcolor="white", color=NAVY_DARK)

    entity("source", "Transaction Source\n(Manual entry / Offline Simulator)")
    process("p1", "1.0\nValidate\nTransaction")
    process("p2", "2.0\nPrepare & Preprocess\nFeatures")
    process("p3", "3.0\nApply Active Model\n(Predict)")
    process("p4", "4.0\nClassify\nRisk Level")
    process("p5", "5.0\nStore &\nGenerate Alert")
    store("d1", "D1 | transactions /\nfraud_predictions")
    store("d2", "D2 | fraud_cases /\nfraud_case_notes")
    store("d3", "D3 | app_settings\n(thresholds, active model)")
    entity("investigator", "Admin\n(Investigator)")

    g.edge("source", "p1", label="raw transaction data")
    g.edge("p1", "p2", label="validated transaction")
    g.edge("p2", "p3", label="feature vector")
    g.edge("p3", "p4", label="fraud probability")
    g.edge("d3", "p4", label="risk thresholds", style="dashed")
    g.edge("d3", "p3", label="active model", style="dashed")
    g.edge("p4", "p5", label="risk level")
    g.edge("p5", "d1", label="prediction record")
    g.edge("p5", "d2", label="fraud case\n(if HIGH/CRITICAL)")
    g.edge("d2", "investigator", label="alert for review")

    return g


# ---------------------------------------------------------------------------
# 5. Sequence diagram — manual transaction -> prediction -> alert
#    (matplotlib: graphviz has no native UML lifelines)
# ---------------------------------------------------------------------------

def build_sequence_diagram() -> None:
    actors = [
        "Admin", "New Transaction\nForm (UI)", "fraud_detector", "predictor\n(active model)",
        "risk_classifier", "crud\n(SQLite)", "investigation",
    ]
    n = len(actors)
    fig, ax = plt.subplots(figsize=(12, 8.5))
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(0, 15)
    ax.axis("off")

    lifeline_top = 14.3
    for i, actor in enumerate(actors):
        ax.add_patch(plt.Rectangle((i - 0.42, lifeline_top - 0.35), 0.84, 0.6, facecolor=NAVY, edgecolor=NAVY_DARK, zorder=3))
        ax.text(i, lifeline_top - 0.05, actor, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold", zorder=4)
        ax.plot([i, i], [0.4, lifeline_top - 0.4], color="#9AA4B2", linestyle="--", linewidth=1, zorder=1)

    def message(y, i_from, i_to, text, dashed=False, color=NAVY):
        style = "->" if not dashed else "-|>"
        arrow = FancyArrowPatch(
            (i_from, y), (i_to, y), arrowstyle="-|>", mutation_scale=14,
            color=color, linestyle="dashed" if dashed else "solid", linewidth=1.4, zorder=2,
        )
        ax.add_patch(arrow)
        mid = (i_from + i_to) / 2
        ax.text(mid, y + 0.12, text, ha="center", va="bottom", fontsize=8)

    steps = [
        (13.3, 0, 1, "Enter transaction details, click 'Detect Transaction'"),
        (12.6, 1, 2, "process_transaction(customer_id, card_id, amount, ...)"),
        (11.9, 2, 5, "validate customer & card exist"),
        (11.2, 2, 5, "check duplicate transaction_id"),
        (10.5, 2, 3, "load_model(active_model_key)"),
        (9.8, 2, 4, "get_risk_thresholds()"),
        (9.1, 3, 2, "fraud_probability", True),
        (8.4, 2, 4, "classify_risk(probability)"),
        (7.7, 4, 2, "risk_level", True),
        (7.0, 2, 5, "create_transaction(...)"),
        (6.3, 2, 5, "create_fraud_prediction(...)"),
        (5.6, 2, 5, "create_fraud_case(...)  [only if HIGH/CRITICAL]"),
        (4.9, 2, 1, "DetectionResult(probability, risk_level, decision, alert_generated)", True),
        (4.2, 1, 0, "show result dialog:\nprobability, risk level, decision", True),
        (3.3, 6, 0, "(later) Admin opens Fraud Investigation\nto review & resolve the case", True, DANGER),
    ]
    for step in steps:
        if len(step) == 4:
            y, i_from, i_to, text = step
            message(y, i_from, i_to, text)
        elif len(step) == 5:
            y, i_from, i_to, text, dashed = step
            message(y, i_from, i_to, text, dashed=dashed)
        else:
            y, i_from, i_to, text, dashed, color = step
            message(y, i_from, i_to, text, dashed=dashed, color=color)

    ax.text(
        n / 2 - 0.5, 1.2,
        "Note: this is the SAME process_transaction() call used by the\n"
        "Offline Simulator — one detection engine for every entry point.",
        ha="center", va="center", fontsize=8.5, style="italic", color="#6B7688",
        bbox=dict(boxstyle="round", facecolor=LIGHT, edgecolor=BORDER),
    )

    ax.set_title("Sequence Diagram — Manual Transaction → Prediction → Alert", fontsize=13, fontweight="bold", color=NAVY, pad=14)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sequence_diagram.png", dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    build_er_diagram().render(OUT_DIR / "er_diagram", cleanup=True)
    build_architecture_diagram().render(OUT_DIR / "architecture_diagram", cleanup=True)
    build_use_case_diagram().render(OUT_DIR / "use_case_diagram", cleanup=True)
    build_dfd_diagram().render(OUT_DIR / "dfd_diagram", cleanup=True)
    build_sequence_diagram()

    print(f"Diagrams written to {OUT_DIR}")


if __name__ == "__main__":
    main()
