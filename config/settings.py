"""
config/settings.py

Central, portable configuration for the Credit Card Fraud Detection System.

IMPORTANT: All paths are derived from this file's location using pathlib, so the
entire project folder can be copied to another machine (or another drive letter,
or a non-Windows OS) without changing a single line of source code. Never hard-code
absolute paths such as C:\\Users\\<name>\\... anywhere else in the project — import
the constants below instead.

Runtime-tunable values (risk thresholds, active model, simulation speed, logging
level) have hard-coded fall-backs here ONLY for first-run bootstrapping. Once the
app has started once, the authoritative values live in the `app_settings` SQLite
table (see src/database/schema.py) and are read through
src/database/crud.py::get_setting() / set_setting(). Nothing in the running
application should read the fallbacks below after first run.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project root — resolved relative to this file, never hard-coded.
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

DATABASE_DIR = PROJECT_ROOT / "database"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
GENERATED_REPORTS_DIR = REPORTS_DIR / "generated"
ASSETS_DIR = PROJECT_ROOT / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
DIAGRAMS_DIR = ASSETS_DIR / "diagrams"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories that must exist for a first run are present.
# (Generated artifacts themselves are gitignored — only the folders are created.)
for _dir in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLE_DATA_DIR,
    DATABASE_DIR,
    MODELS_DIR,
    GENERATED_REPORTS_DIR,
    LOGS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
DATABASE_PATH = DATABASE_DIR / "fraud_detection.db"

TRAINING_DATASET_PATH = RAW_DATA_DIR / "creditcard.csv"
# Second public-style evaluation dataset (Section 18/19), same role as
# TRAINING_DATASET_PATH but a different, richer engineered-feature schema
# ("engineered_transactions" — see src/preprocessing/feature_engineering.py).
# Like creditcard.csv, this is for offline Model Training/Evaluation only —
# it is never used to train the live/active model (Section 41).
ENGINEERED_DATASET_PATH = RAW_DATA_DIR / "credit_card_fraud_detection_100000.csv"
# Synthetic engineered_transactions dataset WITH a real (but noisy) fraud signal,
# produced by scripts/generate_engineered_dataset.py. Unlike the 100,000-row file
# above (almost no learnable signal), a model comparison on this one is meaningful.
SYNTHETIC_ENGINEERED_DATASET_PATH = RAW_DATA_DIR / "synthetic_engineered_transactions_40000.csv"
DEMO_TRANSACTIONS_PATH = SAMPLE_DATA_DIR / "demo_transactions.csv"
# Unseen dataset for EXTERNAL VALIDATION (same engineered_transactions schema, generated with a
# different seed / fraud rate / noise than the training file and with zero overlapping rows).
# Models are scored on it but never trained on it — see src/evaluation/external_validation.py.
EXTERNAL_VALIDATION_DATASET_PATH = RAW_DATA_DIR / "external_validation_transactions_20000.csv"

# ---------------------------------------------------------------------------
# ML models implemented — exactly these three, per project specification
# (BIT 6th-semester scope: Logistic Regression as baseline, Decision Tree
# for interpretability, Random Forest as the stronger ensemble model).
# XGBoost was deliberately removed — it is outside the project's stated
# ML scope, not merely hidden from the UI.
# Keys are used as `model_name` throughout the DB and predictor registry.
# ---------------------------------------------------------------------------
IMPLEMENTED_MODELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}


def model_path(model_key: str) -> Path:
    """Path to the trained model artifact CURRENTLY ACTIVE for a given
    model key -- this is what src/models/predictor.py always loads from.
    Activating a different version (see crud.activate_model_version) works
    by copying that version's versioned artifact onto this fixed path."""
    return MODELS_DIR / f"{model_key}.pkl"


def model_meta_path(model_key: str) -> Path:
    """Path to the preprocessing-artifact bundle (feature order, scaler, encoders)
    that MUST be loaded together with the model (see Section 17A)."""
    return MODELS_DIR / f"{model_key}_meta.json"


def model_versioned_path(model_key: str, version: int) -> Path:
    """Path to a SPECIFIC historical version's model artifact (model
    versioning / doc item 6) -- unlike model_path(), this file is never
    overwritten by a later training run, so an admin can roll back to an
    older version even after retraining."""
    return MODELS_DIR / f"{model_key}_v{version}.pkl"


def model_versioned_meta_path(model_key: str, version: int) -> Path:
    return MODELS_DIR / f"{model_key}_v{version}_meta.json"


# ---------------------------------------------------------------------------
# Risk classification — DEFAULT fallback thresholds only.
# Authoritative values live in app_settings once the DB is initialized.
# Documented as PROJECT-DEFINED thresholds, not an official banking standard.
# ---------------------------------------------------------------------------
DEFAULT_RISK_THRESHOLDS = {
    "low_max": 0.30,      # 0%   - 30%  -> LOW
    "medium_max": 0.70,   # 30%  - 70%  -> MEDIUM
    "high_max": 0.90,     # 70%  - 90%  -> HIGH
    # >= high_max                       -> CRITICAL
}

RISK_LEVELS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")

# ---------------------------------------------------------------------------
# Simulation defaults
# ---------------------------------------------------------------------------
DEFAULT_SIMULATION_INTERVAL_SECONDS = 2
ALLOWED_SIMULATION_INTERVALS = (1, 2, 5, 10)

# ---------------------------------------------------------------------------
# Sample/demo data generation defaults
# ---------------------------------------------------------------------------
DEMO_CUSTOMER_COUNT = 35          # within the required 20-50 range
DEMO_TRANSACTION_COUNT = 1000
DEMO_FRAUD_RATIO = 0.10           # ~100 fraud / ~900 legitimate

# ---------------------------------------------------------------------------
# Default active model (overridable at runtime from Settings, Section 20A/33A)
# ---------------------------------------------------------------------------
DEFAULT_ACTIVE_MODEL = "random_forest"

# ---------------------------------------------------------------------------
# Customer behavioral profiling (Section 26A).
#
# A profile is built from a customer's OWN transaction history — never
# stored redundantly, always recomputed from `transactions` so it can never
# drift out of sync. With too little history the profile is unreliable, so
# anomaly checks that need a baseline are skipped rather than guessed for
# customers below MIN_HISTORY_FOR_PROFILE completed transactions.
# ---------------------------------------------------------------------------
MIN_HISTORY_FOR_PROFILE = 5

# A transaction is "amount-anomalous" when it exceeds the customer's mean
# transaction amount by this multiplier (a simple, explainable rule — NOT a
# statistically fitted threshold).
AMOUNT_ANOMALY_MULTIPLIER = 3.0

# How many of a customer's most recent transactions define their "known
# devices" set for new-device detection.
KNOWN_DEVICE_HISTORY_WINDOW = 20

# Two transactions from DIFFERENT locations for the SAME customer within
# this many minutes of each other are flagged as an "impossible/very
# unlikely travel" pattern (Section 5-style addition). This is a simple
# rule, not real geodistance/GPS-based travel-time modelling.
IMPOSSIBLE_TRAVEL_WINDOW_MINUTES = 30

# ---------------------------------------------------------------------------
# Transaction velocity detection (Section 5-style addition) — a simple,
# explainable rule (not another ML model): how many transactions from a
# customer within the window is "high velocity".
# ---------------------------------------------------------------------------
VELOCITY_SHORT_WINDOW_MINUTES = 5
VELOCITY_SHORT_WINDOW_THRESHOLD_COUNT = 3     # 3+ transactions in 5 minutes

VELOCITY_LONG_WINDOW_MINUTES = 60
VELOCITY_LONG_WINDOW_THRESHOLD_COUNT = 6      # 6+ transactions in 1 hour

# ---------------------------------------------------------------------------
# Rule-based risk aggregation (Section 26A / doc item 3).
#
# IMPORTANT — read before changing these numbers:
# These per-flag weights and the overall cap are a PROJECT-DEFINED
# aggregation mechanism for a BIT 6th-semester academic prototype. They are
# NOT empirically calibrated or statistically validated against real fraud
# outcomes, and must never be presented in documentation/UI as such. The
# model's own `fraud_probability` (stored unchanged in fraud_predictions)
# is what Model Evaluation reports on; these weights only nudge the
# separate `rule_score` used for the risk-LEVEL/workflow decision.
# ---------------------------------------------------------------------------
RULE_FLAG_WEIGHTS = {
    "amount": 0.15,      # transaction far above the customer's typical amount
    "velocity": 0.15,    # too many transactions in a short window
    "merchant": 0.08,    # merchant category the customer doesn't normally use
    "time": 0.08,        # outside the customer's typical active hours
    "device": 0.10,      # device not seen before for this customer
    "location": 0.12,    # location unusual for this customer / impossible travel
    "network": 0.12,     # unfamiliar/foreign IP, or a locally-flagged VPN/proxy/blocked IP
}
RULE_ADJUSTMENT_CAP = 0.40  # rule flags alone can never push the score up by more than this

# ---------------------------------------------------------------------------
# Network / IP risk (doc item 3) — deliberately simple, LOCAL rules, not an
# external VPN/geolocation API: a small maintained list of known-trusted
# and known-blocked IPs/ranges, plus explicit VPN/proxy flags on demo data.
# For a semester project this is sufficient to demonstrate the concept
# (known customer IP -> low risk, new/foreign IP -> medium/high,
# VPN/proxy or blocked IP -> high/critical) without any live network call.
# ---------------------------------------------------------------------------
NETWORK_TRUSTED_TYPES = {"Home Network", "Mobile Data"}
NETWORK_HIGH_RISK_TYPES = {"VPN", "Proxy", "Public WiFi"}

# A tiny, locally-maintained blocklist (IP prefixes) for demo purposes —
# any transaction whose ip_address starts with one of these is flagged
# CRITICAL regardless of anything else about the network_type field.
BLOCKED_IP_PREFIXES = {"198.51.100.", "203.0.113."}  # RFC 5737 TEST-NET ranges, safe placeholders

# ---------------------------------------------------------------------------
# Automatic card blocking (doc item 4). Risk levels in this set trigger an
# immediate, automatic card block the moment fraud_detector classifies a
# transaction — before any human investigates. Deliberately conservative
# (CRITICAL only): a false positive here is inconvenient (customer's card
# temporarily blocked) but reversible by an investigator marking the case
# a false positive (which auto-unblocks it); silently letting a CRITICAL
# transaction through until a human gets to it is the worse failure mode.
# ---------------------------------------------------------------------------
CARD_AUTO_BLOCK_RISK_LEVELS = {"CRITICAL"}

# ---------------------------------------------------------------------------
# Security (Section 11: login lockout + session timeout)
# ---------------------------------------------------------------------------
FAILED_LOGIN_LOCKOUT_THRESHOLD = 5     # consecutive failed attempts before lockout
LOGIN_LOCKOUT_MINUTES = 15             # how long an account stays locked
SESSION_TIMEOUT_MINUTES = 30           # idle-time before the session is considered expired

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
DEFAULT_LOG_LEVEL = "INFO"
LOG_FILE_PATH = LOGS_DIR / "app.log"

# ---------------------------------------------------------------------------
# Currency formatting (South Asian digit grouping, e.g. Rs. 1,85,000)
# The actual formatting helper lives in src/database/crud.py-adjacent utils
# (src/utils/formatting.py) — this constant documents the symbol used app-wide.
# ---------------------------------------------------------------------------
CURRENCY_SYMBOL = "Rs."

# ---------------------------------------------------------------------------
# Application metadata
# ---------------------------------------------------------------------------
APP_NAME = "Credit Card Fraud Detection System"
APP_VERSION = "1.0.0"
ACADEMIC_DISCLAIMER = (
    "Academic prototype (BIT 6th Semester). Not connected to any real bank or "
    "payment network. All customer, card, and transaction data is synthetic/demo "
    "data. Risk thresholds are project-defined, not an official banking standard."
)
