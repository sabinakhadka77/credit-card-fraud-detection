# Credit Card Fraud Detection System
### Real-Time Transaction Monitoring Using Data Mining and Machine Learning
**BIT 6th Semester Final Project — Academic Prototype**

> This is an offline, local desktop simulation of how a bank might monitor
> credit card transactions using machine learning. It is **not** connected to
> any real bank, payment network, or cloud service. All customers, cards, and
> transactions are synthetic/demo data.

---

## Status

All core functionality is complete and automated-tested: database, sample
data generation (with tunable difficulty), the ML pipeline, three trained
models with cross-validation/tuning/calibration, model evaluation (per
dataset, with real ROC/PR/calibration curves), a full ML-vs-full-system
evaluation, the fraud detection engine, live monitoring, alerts and
investigation, and the complete GUI. 397 automated tests pass
(`pytest tests/ -v`).

**Known, honestly-documented gaps** — not silently missing, called out so you
know what to check before a viva/demo:
- **The Model Evaluation PDF report** (`src/reports/report_generator.py`)
  only reports the metrics of whichever model is currently *active* for live
  prediction — it does not yet show the same per-dataset grouping as the
  Model Evaluation *screen* (which does; see "Evaluation" below). Generate
  the PDF right after training the model you want documented.
- **Diagrams** (`scripts/generate_diagrams.py`) require the Graphviz system
  binary and have not been (re)generated as part of this pass — see
  "Diagrams" below.
- An optional PyInstaller `.exe` build has not been attempted.

## Demo Credentials

On first run, `main.py` initializes the database and creates one default
administrator account automatically (see `src/database/seed.py`):

| Role  | Username | Password    |
|-------|----------|-------------|
| Admin | `admin`  | `Admin@123` |

This is a documented academic-prototype default, not a hidden one — a real
deployment would never ship a hard-coded default password, which is exactly
why the app **forces a password change on first login** (you cannot dismiss
the dialog and keep using `Admin@123`).

**Customers screen (admin):** a clean list (search, **+ Add Customer**, one **Open ›**
button per row — or double-click a row). Opening a customer shows their **personal
page**: key figures (transactions, total spending, high/critical-risk count, open fraud
cases, cards), contact details, and tabs for **Transactions** (risk filter, paging;
select one to see its fraud score and the reasons it was flagged), **Cards** and
**Fraud Cases**. Edit, Deactivate and **Create Login** are on that page.

Customer logins: **Customers → Open → Create Login**. It suggests a username and a
random temporary password; the customer is forced to choose their own password at
first sign-in. A customer then sees only the Dashboard, Transactions and Fraud Alerts
screens, filtered to their own data.

## Requirements

- Python 3.10 or 3.11
- Windows, macOS, or Linux
- No internet connection required after `pip install -r requirements.txt`

## Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Running

```bash
python main.py
```

or on Windows, double-click `run.bat`. Startup failures (a locked or
old-format database, a missing write permission) are caught and shown in a
readable dialog — see `src/utils/error_handling.py` — instead of a silent
console traceback.

## Database

All 9 required tables (`users`, `customers`, `cards`, `transactions`,
`fraud_predictions`, `fraud_cases`, `fraud_case_notes`,
`model_training_runs`, `app_settings`) are defined in
`src/database/schema.py` with foreign keys enforced. `crud.py` provides
every read/write operation the UI and detection engine use — parameterized
queries only, no string-built SQL.

The database file is created automatically at `database/fraud_detection.db`
the first time `initialize_schema()` runs. **It also upgrades an existing
database file in place**: `CREATE TABLE IF NOT EXISTS` alone never adds a
column to a table that already exists, so a database created by an older
version of this app is diffed against the current schema on every startup,
missing columns are added with `ALTER TABLE`, and `PRAGMA user_version`
tracks which migrations have run (see the module docstring in
`schema.py` for exactly what is and isn't handled automatically). If you
ever hit a startup error mentioning "no such column" on an old database,
just restart the app — this is what fixes it.

```bash
pytest tests/test_database.py tests/test_schema_migration.py -v
```

## Sample / Demo Data

`scripts/generate_demo_data.py` generates synthetic bank data — this is
**never real customer or transaction data**:

- 20–50 demo customers (default 35) → inserted into `customers`
- 1–3 cards per customer, masked → inserted into `cards`
- ~1,000 demo transactions (~90/10 legitimate/fraud split, not forced
  exactly) → written to `data/sample/demo_transactions.csv` only.
  Transactions are **not** inserted into the `transactions` table by this
  script — the Offline Simulator / manual entry is the single code path
  that feeds a transaction through the real fraud-detection engine and
  stores it.

```bash
python scripts/generate_demo_data.py                       # defaults: 35 customers, 1000 transactions, realistic
python scripts/generate_demo_data.py --customers 40 --transactions 1000 --seed 7
python scripts/generate_demo_data.py --difficulty hard      # more overlap between fraud and legitimate behaviour
python scripts/generate_demo_data.py --reset                # clears previously generated customers/cards
                                                              # (cascades to dependent cards/transactions/
                                                              # predictions/cases) — required before a second
                                                              # run, or you'll hit a UNIQUE constraint error.
```

### `--difficulty`: why this exists

The first version of this generator made every fraud row an obvious
outlier (huge amount, 3 a.m., a new city, a new device). Every model then
scored ~100% on it, which "proves" nothing about which model is actually
better. `--difficulty` (default `realistic`) instead mixes four fraud
typologies and adds unusual-but-innocent legitimate transactions:

| Typology | Roughly | What makes it hard to catch |
|---|---|---|
| `takeover` | 40% of fraud | Large amount, odd hour, new city and device — the "obvious" case |
| `card_testing` | 15% | Several small online charges, any time of day |
| `moderate` | 15% | 2.5–6× the customer's usual amount, evening/night |
| `stealth` | 30% | Normal amount, normal hour, normal category — only the city or device is unfamiliar. **A global ML model literally cannot see this** (it has no "is this the customer's usual device" feature); only the per-customer behaviour-profile rules in `src/detection/` can. |

`--difficulty easy` keeps the original single-pattern behaviour (useful for
a quick demo or for regression tests that need clearly-separable data).
`--difficulty hard` increases the share of stealth fraud and unusual
legitimate behaviour further. All of this is a **documented assumption**
about what fraud might look like, not a measurement of real fraud.

```bash
pytest tests/test_sample_data.py -v
```

## ML Pipeline

**Three dataset schemas are supported, and kept deliberately separate — this
is the single most important design decision in the ML layer:**

| Schema | Columns | Used for |
|---|---|---|
| `bank_transactions` | `amount, transaction_time, merchant_category, location, device, transaction_type, is_fraud` | Training the **active** model used by live inference (manual entry, Offline Simulator, CSV replay) — the only fields any live transaction can actually supply. |
| `creditcard` | `Time, V1..V28, Amount, Class` | The public anonymized Kaggle-style dataset (optional, download separately), for offline evaluation only. V1-V28 are PCA components of undisclosed original bank features — they cannot be derived from a merchant name or location, so this schema is never used for live inference. |
| `engineered_transactions` | `Transaction_ID, Amount, Hour, Merchant_Category, Transaction_Type, Country_Type, Card_Present, Distance_From_Home_km, Transactions_Last_24h, Failed_Attempts, Device_Trust_Score, Account_Age_Days, Previous_Fraud_Count, Merchant_Risk_Score, Is_Fraud` | Two evaluation-only datasets ship in this schema — see "Which evaluation dataset do I use?" below. Several columns (device trust, prior-fraud count, account age, 24h velocity) come from account/device history a live transaction has no way to supply. |

Pipeline stages (`src/preprocessing/`), run in this order to avoid data
leakage:

```
load_dataset() -> detect_dataset_schema() -> clean_dataset()
    -> engineer_*_features()
    -> train_test_split_stratified()
    -> fit preprocessor (ColumnTransformer: StandardScaler + OneHotEncoder)
       on X_train ONLY, transform both
    -> apply_imbalance_handling() (SMOTE or class_weight) on the
       TRANSFORMED TRAINING SPLIT ONLY
```

`prepare_dataset(df)` returns a `PreparedData` bundle (`X_train`, `X_test`,
`y_train`, `y_test`, the fitted `preprocessor`, `feature_names`, `schema`,
plus the un-resampled `X_train_features` / `y_train_original` used by
cross-validation and calibration below) ready to hand to any model trainer.

```bash
pytest tests/test_preprocessing.py -v
```

### Which evaluation dataset do I use?

Two files ship under `data/raw/`, in the same schema, for a specific reason:

| File | Rows | Fraud rate | Best model's ROC-AUC | Use it to… |
|---|---|---|---|---|
| `credit_card_fraud_detection_100000.csv` | 100,000 | 0.5% | ~0.72 (near random for a Decision Tree, ~0.52) | show what happens when a dataset carries almost no learnable signal — **no feature correlates with the label above ~0.03**. Useful as a negative control / cautionary example, not for comparing models. |
| `synthetic_engineered_transactions_40000.csv` | 40,000 | ~2.5% | ~0.97 (Random Forest) | **actually compare the three models** — this file's label is generated from documented, noisy threshold rules (large amount, night time, card-not-present, international, velocity, failed attempts, low device trust, new account, risky merchant, plus four scenario interactions), so the models separate meaningfully instead of tying near 100% or near 50%. Regenerate or make it harder/easier with `scripts/generate_engineered_dataset.py --noise 1.5 --signal 2.0`. |

Both are entirely synthetic; neither is a claim about real bank data.

### External validation: testing the trained models on another dataset

A single 80/20 split of one file only shows that a model works on *held-out rows
of the data it trained on*. To show it generalises, the trained models are also
scored on a **second file they have never seen**:

| File | Rows | Fraud rate | Role |
|---|---|---|---|
| `external_validation_transactions_20000.csv` | 20,000 | 3.58% | Unseen test file, `engineered_transactions` schema. Generated with a different seed (2026), fraud rate and noise level (1.2 vs 1.0) than the training file; **zero rows overlap** with `synthetic_engineered_transactions_40000.csv` (checked by a test). Test-only — it is deliberately not offered on the Model Training screen. |

```bash
python scripts/external_validation.py                          # train on the 40k file in a sandbox, test on the unseen file
python scripts/external_validation.py --use-saved --train synthetic   # score the models you already trained in the GUI
python scripts/external_validation.py --train synthetic --test path/to/other.csv   # your own labelled file
python scripts/external_validation.py --fast                   # quicker, no CV/calibration
```

Or in the GUI: **Model Evaluation → Test on Another Dataset (External Validation)**
— pick which trained models, pick the bundled file or **Browse…** to any CSV, click
*Run External Validation*.

How it stays honest (`src/evaluation/external_validation.py`, 25 tests):
- the model's saved preprocessor is only `transform()`-ed — nothing is re-fitted;
- the model's own saved decision threshold is used (the 0.5 result is shown too);
- a file in a different column layout is **refused** with a clear message, never mis-scored;
- duplicate rows, rows with missing feature values and categories the model never saw
  in training are counted and reported, not silently hidden;
- the report puts the held-out-split score next to the external-file score so the
  generalisation gap is visible.

Real numbers (sandbox mode, 5-fold CV + calibration, class-weight; report in
`reports/generated/external_validation_*.md`):

| Model | F1 (train split → external) | ROC-AUC | PR-AUC |
|---|---|---|---|
| Logistic Regression | 0.532 → 0.525 | 0.962 → 0.946 | 0.528 → 0.526 |
| Decision Tree | 0.508 → 0.499 | 0.870 → 0.810 | 0.434 → 0.409 |
| Random Forest | 0.531 → 0.521 | 0.968 → 0.954 | 0.562 → 0.539 |

**Limitation to state honestly in the report/viva:** the external file is synthetic and
produced by the same family of fraud rules as the training file (with a different seed,
rate and noise), so it proves the models generalise to *new samples*, not to *real bank
data*. For a genuinely independent test, supply a real labelled file that uses one of
the supported column layouts through `--test` / **Browse…**.

### Reproducible model benchmark

```bash
python scripts/benchmark_models.py --dataset demo         # bank_transactions schema, thorough (CV+calibration+tuned threshold)
python scripts/benchmark_models.py --dataset synthetic     # the meaningful comparison — see numbers below
python scripts/benchmark_models.py --dataset weak          # the 100k file — the negative control
python scripts/benchmark_models.py --dataset synthetic --tune   # + hyperparameter search (slower)
```

Runs entirely in a sandboxed temp database/models folder — your real
trained models and active model are never touched. Writes a Markdown +
JSON report to `reports/generated/`. Real numbers from one run (seed 42,
class-weight imbalance handling, 5-fold CV):

**`synthetic_engineered_transactions_40000.csv`** (8,000-row test split, 197 fraud) — the meaningful comparison:

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | CV F1 (5-fold) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.290 | 0.500 | 0.569 | 0.532 | 0.962 | 0.528 | 0.288 ± 0.003 |
| Decision Tree | 0.271 | 0.502 | 0.513 | 0.508 | 0.870 | 0.434 | 0.373 ± 0.017 |
| Random Forest | 0.273 | 0.474 | 0.604 | 0.531 | **0.968** | **0.562** | **0.517 ± 0.031** |

**`credit_card_fraud_detection_100000.csv`** (20,000-row test split, 104 fraud) — the negative control:

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.029 | 0.154 | 0.049 | 0.717 |
| Decision Tree | 0.027 | 0.115 | 0.044 | 0.570 |
| Random Forest | 0.020 | 0.077 | 0.032 | 0.667 |

Note how close the three models look on a *single* 80/20 split of the demo
data (only ~19–20 fraud cases in the test set — too few to tell models
apart reliably) versus how clearly 5-fold cross-validation on the 40,000-row
file separates them (Random Forest's F1 is 0.517 ± 0.031 vs ~0.29–0.37 for
the others). **This is the argument for cross-validation, not a single
train/test split**, on a small or imbalanced dataset.

## Machine Learning

All three required algorithms (`src/models/`) share a
`build_model(class_weight, random_state, y_train, **kwargs)` signature so
`trainer.py` can train any of them the same way:

- `logistic_regression.py` — baseline linear model (`PARAM_GRID`: `C`)
- `decision_tree.py` — interpretable single tree (`PARAM_GRID`: `max_depth`,
  `min_samples_leaf`, `criterion`)
- `random_forest.py` — ensemble, and the default active model (`PARAM_GRID`:
  `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`)

`src/models/trainer.py` is the single place a model gets trained, with two
modes via `TrainingOptions`:

- **default** (all options off) — one fit, default 0.5 threshold; fast,
  what the unit tests use.
- **`TrainingOptions.thorough()`** — the recommended setting for the real
  demo/report:
  1. stratified k-fold cross-validation on the training split (mean ± std,
     re-fitting the scaler/encoder/SMOTE inside every fold — no leakage);
  2. optional randomized hyperparameter search, scored on PR-AUC (the right
     metric for imbalanced fraud data);
  3. probability calibration (Platt scaling below 300 positives, isotonic
     regression above) fitted on **out-of-fold** training predictions —
     SMOTE/class-weighting both inflate raw probabilities, so `predict_proba`
     alone should not be trusted as a real percentage; the app's risk bands
     (LOW/MEDIUM/HIGH/CRITICAL) are only honest once this is done;
  4. a decision threshold chosen to maximise F1 (or F2, recall-weighted)
     from those same out-of-fold predictions — never from the test set —
     with a safety fallback to 0.5 when there are too few fraud examples
     (<10) or the scores carry no separating signal;
  5. the untouched test set is evaluated **exactly once**, at the end.

Every training run gets a permanent, versioned artifact file (never
overwritten) with a SHA-256 checksum, re-verified whenever the model is
loaded (`ModelIntegrityError` if it doesn't match — catches a corrupted or
swapped file; `src/models/predictor.py`). **Only a model trained on the
live-inference `bank_transactions` schema is ever copied onto the active
path and marked active** — training on a public evaluation dataset is kept
as a versioned artifact for the Model Evaluation screen but can never
silently replace the live model.

```bash
pytest tests/test_models.py tests/test_model_versioning.py tests/test_model_schema_isolation.py tests/test_validation.py -v
```

## Evaluation

`src/evaluation/`:

- `metrics.py` — accuracy/precision/recall/F1/ROC-AUC/PR-AUC/Brier score
  from real predictions on the untouched test set (never fabricated), plus
  `build_curve_bundle()` which stores the actual ROC/PR/calibration curve
  points (downsampled to ≤200) next to each model, so the Model Evaluation
  screen draws **real curves**, not reconstructions from a single AUC number.
- `model_comparison.py` — `build_comparison_table()`, `select_best_model()`
  (ranks by F1 first, never by accuracy alone — falls back through
  PR-AUC/ROC-AUC/recall/precision), `get_feature_importance()`, and the
  ROC/PR/calibration comparison-figure helpers.
- `saved_runs.py` — reads back every trained run, **grouped by dataset**, so
  a run on the demo data and a run on the 40,000-row synthetic file are
  never compared as if they were the same experiment.
- `validation.py` — cross-validation, hyperparameter search, out-of-fold
  probabilities, and threshold selection (used by `trainer.py`, described
  above).
- `system_evaluation.py` — see "System Evaluation" below.

The **Model Evaluation screen** (`ui/model_evaluation.py`) has a dataset
picker; picking a dataset shows the metric table/chart, real ROC/PR/
calibration curves, confusion matrix and feature importance for every model
trained on *that* dataset only. It also embeds the system evaluation
(below), with a button to run it directly from the GUI.

```bash
pytest tests/test_evaluation.py tests/test_model_evaluation_ui.py -v
```

## System Evaluation: ML Model Alone vs the Full System

The risk level an analyst actually sees — and whether a transaction is
auto-blocked or opens a case — comes from the ML probability **plus** a
capped bonus from the behaviour/velocity/device/location/network rule
engine (`src/detection/fraud_detector.py`). The Model Evaluation screen only
measures the raw ML model, so on its own it says nothing about what the
system actually does. `src/evaluation/system_evaluation.py` closes that gap:

- trains the live model on one synthetic dataset (`train_seed`);
- replays a **different** synthetic dataset (`eval_seed` — different
  customers, different transactions) through the real `process_transaction()`
  engine, in chronological order, so every customer's behaviour profile is
  built only from that customer's own past;
- compares **ML model alone** (its own tuned threshold) against
  **System: alerts** (HIGH/CRITICAL — what actually opens a fraud case) and
  **System: review + alerts** (MEDIUM and above);
- reports recall **per fraud typology**, because the interesting question is
  not "is the number bigger" but *which* fraud the rule engine catches that
  the ML model alone cannot.

```bash
python scripts/run_system_evaluation.py                       # ~1 minute
python scripts/run_system_evaluation.py --model decision_tree --difficulty hard
```

Real result (Random Forest, realistic difficulty, established customers —
i.e. excluding each customer's first few transactions before any profile
exists):

| Decision rule | Precision | Recall | F1 | False-positive rate | PR-AUC |
|---|---|---|---|---|---|
| ML model alone | 0.482 | 0.736 | 0.582 | 0.083 | 0.727 |
| System: alerts (HIGH/CRITICAL) | 0.835 | 0.648 | 0.730 | **0.013** | **0.775** |
| System: review + alerts (MEDIUM+) | 0.435 | 0.800 | 0.563 | 0.108 | — |

Recall by fraud typology tells the real story of *why*:

| Typology | ML alone | System alerts |
|---|---|---|
| `takeover` (huge amount, 3 a.m., new city+device) | 0.99 | 0.99 |
| `moderate` | 0.76 | 0.47 (but higher precision) |
| `card_testing` | 0.67 | 0.40 |
| `stealth` (normal amount/hour — only the city/device is new) | **0.08** | **0.00** at the HIGH/CRITICAL alert level, but **0.16** once MEDIUM-level review is counted |

The ML model is trained on population-wide features, so it has no way to
know a transaction is unusual **for this specific customer** — `stealth`
fraud is close to invisible to it (and mostly to the alert-level rules too;
it only becomes visible once MEDIUM-level review is included, since the
"new city" / "new device" flags are exactly what raises those transactions
out of LOW). This demonstrates the *mechanism* (a global model cannot see
per-customer novelty; profile rules can attempt to), not a measured
real-bank result — the rule weights in `config.settings.RULE_FLAG_WEIGHTS`
are project-defined, not statistically fitted, and `stealth` fraud is
*defined* as "only the location/device rule can catch this," which is a
built-in advantage for the rule engine on this synthetic data by
construction.

```bash
pytest tests/test_system_evaluation.py -v
```

## Fraud Detection Engine

`src/detection/fraud_detector.py`'s `process_transaction()` is the single
function used identically by the manual "New Transaction" form, the Offline
Simulator, and (implicitly) the Live Monitor. For one transaction it: runs
the active ML model, builds the customer's behavioural profile (amount,
time-of-day, merchant, location, device — needs `MIN_HISTORY_FOR_PROFILE`
= 5 prior transactions to be reliable), checks travel-pattern and velocity
rules, checks network/IP risk, combines the ML probability with a capped
rule-engine bonus into `rule_score`, classifies risk (LOW/MEDIUM/HIGH/
CRITICAL), auto-blocks the card on CRITICAL, opens a fraud case when an
alert is warranted, and writes an explicit, per-flag human-readable
explanation — never a bare number.

Model integrity (`ModelIntegrityError`), a missing model
(`ModelNotFoundError`), a schema mismatch (`FeatureMismatchError`,
`UnsupportedModelSchemaError`) and invalid input
(`TransactionValidationError`) all raise clear, specific errors rather than
silently mis-predicting or crashing.

```bash
pytest tests/test_detection.py tests/test_behavior_profile.py tests/test_velocity.py tests/test_network_risk.py tests/test_card_auto_block.py -v
```

## Explanations, Customer Alerts, and What Happens After a Verdict

A flagged transaction is never explained by a bare "fraud probability: 0.81"
number. `process_transaction()` writes an ML-vs-rule-engine breakdown, then
each **individual rule that fired**, categorized and severity-rated —
e.g. `Location anomaly (Medium): transaction from an unfamiliar city`, or
`Velocity anomaly (High): 6 transactions in the last 24h, above this
customer's normal pattern` (spending-frequency/velocity is exactly one of
the categories checked; see `src/detection/behavior_profile.py` and
`velocity_check.py`). This full reason list is stored per-case
(`fraud_cases.reasons`) and shown to an admin in two places:

- **Fraud Investigation** — the working queue; the reasons sit right above
  the status-change buttons, and an **Alert Customer** button
  (`src/detection/investigation.py::notify_customer`) sends the customer
  those SAME specific reasons — not a re-summarized or dumbed-down version,
  the identical explanation list an investigator sees.
- **Fraud Alerts** — the read-only case-detail popup has the same reasons
  panel and Alert Customer button, for a quicker look without opening the
  full investigation workflow.

This project has no real SMS/email gateway (see "Known gaps"), so the alert
is **simulated**: nothing is actually delivered, but the exact message is
shown to the investigator, written to `logs/app.log`, and permanently
recorded as a case note with a full audit-log entry — a real, timestamped
record of what the customer was told and when, same as every other case
action. Alerting works regardless of the case's current status (Pending,
Under Review, etc.) — an investigator can warn a customer while still
reviewing, not only after a final verdict.

**What happens after a case is resolved as genuine or fraud** (the status
state machine, `src/detection/investigation.py`, matching `fraud_cases`'
`CHECK` constraint):

```
Pending -> Under Review -> Confirmed Fraud -> Resolved
                        \-> False Positive  -/
```

Every transition **requires a documented reason** (`confirm_fraud()` /
`mark_false_positive()` both raise `EmptyNoteError` on a blank reason) and
is written to the append-only `fraud_case_notes` audit trail, timestamped
and attributed to the investigator — the case file always shows exactly
who decided what, and why. **Marking a case a false positive automatically
unblocks the card** if `process_transaction()` had auto-blocked it on the
original CRITICAL classification — the customer isn't left locked out
because of a prediction an investigator has since overturned. `Resolved`
is terminal; the UI only ever offers the two legal next statuses for
whatever state a case is currently in (`allowed_next_statuses()`), so it's
structurally impossible to skip straight from Pending to Resolved.

A customer can also report one of their own transactions as unauthorized
(`report_transaction_as_fraud()`) — this either adds their report as a
note on an existing case (if the model already flagged it) or opens a new
`CUSTOMER_REPORTED` case, entering the exact same workflow above. A
customer may only ever report a transaction that's actually theirs —
enforced in the function itself, not just hidden in the UI.

```bash
pytest tests/test_investigation.py tests/test_investigation_ui.py tests/test_fraud_reporting.py -v
```

## GUI

`python main.py` boots the full flow: `sys.excepthook`/`threading.excepthook`
installed first (any later unhandled error is logged to `logs/app.log` and
shown in a message box, never silently swallowed) → schema init/migration
→ default admin seed → **Login window** (forces a password change on first
login) → the main application shell (`ui/main_window.py`) with a
role-filtered sidebar.

**Admin screens** (all in `ui/`):

| Screen | File | What it does |
|---|---|---|
| Dashboard | `dashboard.py` | Bank-wide KPIs, 14-day volume chart, risk/fraud-type charts, recent alerts |
| Customers | `customers.py` | Search, add, edit, deactivate customers |
| Cards | `cards.py` | Add cards, block/unblock, always masked |
| Transactions | `transactions.py` | Filtered/paginated list + manual "New Transaction" test form calling the real detection engine |
| Live Monitor | `live_monitor.py` | Start/Pause/Stop the Offline Simulator (`SimulatorWorker` on a background `QThread`), live feed, dataset-sync stats panel |
| Fraud Alerts | `fraud_alerts.py` | Read-only alert list with a status filter and case-detail popup |
| Fraud Investigation | `investigation.py` | Master-detail workflow; shows the SPECIFIC reasons a transaction was flagged (location, velocity/spending frequency, amount, device — never just a bare probability), an **Alert Customer** button that sends those reasons (simulated — logged + recorded as a permanent case note; see "Customer Alerts" below), and status-transition buttons that only ever offer legal next statuses |
| Model Training | `model_training.py` | Trains the 3 models on a background thread with selectable dataset (including the new synthetic one), imbalance method, and thorough validation (CV/tuning/calibration) toggle |
| Model Evaluation | `model_evaluation.py` | Per-dataset metric comparison, real ROC/PR/calibration curves, confusion matrix, feature importance, and the ML-vs-full-system evaluation |
| Reports | *(uses `src/reports/report_generator.py`)* | Transaction/Fraud CSV exports and a Model Evaluation PDF |
| Settings | `settings.py` | Risk thresholds, active model (restricted to models trained on the live-inference schema), simulation speed, DB backup, Reset Demo Data, logging level — every value takes effect on the next engine call, no restart needed |

**Customer screens**: Dashboard (own cards/totals/transactions only),
Transactions (own only, no "New Transaction" button), Fraud Alerts (own
cases only, read-only). Enforced both by `ui/main_window.py`'s sidebar
filter and independently again inside each screen via `session.customer_id`.

```bash
pytest tests/test_ui_smoke.py tests/test_gui_backend.py tests/test_forced_password_change.py -v
```

## Diagrams

Formal diagrams for the report can be generated by
`scripts/generate_diagrams.py` into `assets/diagrams/` (Entity-Relationship,
System Architecture, Use Case, Data Flow, Sequence). **This has not been
re-run as part of this pass** — do so before the viva if the schema or
pipeline changed:

```bash
python scripts/generate_diagrams.py
```

Requires the Graphviz **system binary** (not just the `pip install
graphviz` Python wrapper already in `requirements.txt`): Windows
(`winget install Graphviz.Graphviz` or the installer from graphviz.org),
macOS (`brew install graphviz`), Linux (`sudo apt install graphviz`). If
`dot` isn't on PATH, the ER/architecture/use-case/DFD diagrams fail to
render; the sequence diagram (matplotlib only) is unaffected.

## Testing

```bash
pytest tests/ -v
```

333 tests pass as of this pass (~2 minutes, headless via
`QT_QPA_PLATFORM=offscreen`, already set by the GUI test files). Every test
uses a temp SQLite database (`tests/conftest.py::temp_db`) and a temp
models folder (`tests/conftest.py::isolated_models_dir`) — never
`database/fraud_detection.db` or the real `models/` folder.

| Test file | Covers |
|---|---|
| `test_database.py`, `test_schema_migration.py` | CRUD + automatic schema migration on an old database file |
| `test_sample_data.py` | Demo data generation, difficulty typologies, validation |
| `test_engineered_dataset.py` | The synthetic 40,000-row generator: schema-valid, reproducible, learnable-but-not-trivial |
| `test_preprocessing.py` | Cleaning, feature engineering, scaling, the full pipeline |
| `test_models.py`, `test_model_versioning.py`, `test_model_schema_isolation.py` | Training/saving/loading each model, versioned artifacts + checksums, schema isolation |
| `test_validation.py` | Cross-validation, hyperparameter search, out-of-fold calibration, threshold selection |
| `test_evaluation.py`, `test_model_evaluation_ui.py` | Metrics, confusion matrix, model comparison, per-dataset grouping in the GUI, and the External Validation panel |
| `test_external_validation.py` | Scoring saved models on an unseen file: no re-fitting, own threshold, schema refusal, honest accounting of dropped/unseen rows, no overlap with the training file |
| `test_system_evaluation.py` | ML-alone vs full-system metrics (hand-checked arithmetic + one sandboxed end-to-end run) |
| `test_detection.py`, `test_behavior_profile.py`, `test_velocity.py`, `test_network_risk.py`, `test_card_auto_block.py` | The fraud detection engine and every rule category |
| `test_simulation.py`, `test_dataset_sync.py` | Offline simulator: CSV loading, sequential processing, alerts, thread start/pause/stop |
| `test_investigation.py`, `test_fraud_reporting.py` | Case status state machine, authorization, note audit trail |
| `test_gui_backend.py`, `test_ui_smoke.py`, `test_forced_password_change.py` | Session manager, default-admin seeding, dashboard queries, every screen builds headlessly, login flow incl. forced password change |
| `test_security_hardening.py` | Password hashing, lockout, forced change enforcement |
| `test_reports.py` | CSV/PDF report generation, real output only |

## Project Structure

```
config/       Application settings, paths, thresholds, model registry
data/         Sample and raw datasets (see "ML Pipeline" above)
database/     SQLite file (created on first run)
models/       Trained model bundles (.pkl + _meta.json), created on first training run
reports/      Generated CSV/PDF reports and reports/generated/ (benchmark + system-evaluation output)
scripts/      generate_demo_data.py, generate_engineered_dataset.py, benchmark_models.py, external_validation.py,
              run_system_evaluation.py, generate_diagrams.py
src/          database/ preprocessing/ models/ detection/ evaluation/ reports/ session/ utils/
ui/           One file per screen + login_window.py, main_window.py, theme.py
tests/        One test file per area, described above
```

## Academic Disclaimer

This system is a prototype built for BIT 6th-semester coursework. It
demonstrates data mining and machine learning concepts (data cleaning,
preprocessing, imbalanced classification, cross-validation, calibration,
model evaluation, real-time inference simulation) in a local desktop
application. It is **not** a production banking security system and must
not be used to process real financial data.
