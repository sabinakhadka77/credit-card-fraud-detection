### System evaluation: ML model alone vs full system (ML + rule engine)

Model: **random_forest** (tuned threshold 0.291), trained on synthetic data (seed 42, 1,000 rows) and evaluated on a DIFFERENT synthetic dataset (seed 2026, 1,500 transactions, 35 customers), difficulty *realistic*, replayed in time order through the real detection engine. Generated 2026-09-26 06:24.

Note: the three decision rules use different operating points (the model's tuned threshold vs the system's fixed risk bands), so compare them by **PR-AUC**; precision and recall are trade-offs, not a like-for-like win.

**Customers with a usable history (>= 5 earlier transactions)** — 1,325 transactions, 125 fraud

| Decision rule | Precision | Recall | F1 | False-positive rate | Flagged per 1,000 | PR-AUC |
|---|---|---|---|---|---|---|
| ML model alone | 0.508 | 0.728 | 0.599 | 0.073 | 135 | 0.725 |
| System: alerts (HIGH/CRITICAL) | 0.857 | 0.672 | 0.753 | 0.012 | 74 | 0.780 |
| System: review + alerts (MEDIUM+) | 0.429 | 0.792 | 0.556 | 0.110 | 174 | - |

Recall by fraud typology (and why):

| Typology | Cases | ML alone | System alerts | System review+alerts | Rules fired | Mean ML score | Mean system score |
|---|---|---|---|---|---|---|---|
| card_testing | 15 | 0.60 | 0.40 | 0.80 | 0.80 | 0.44 | 0.60 |
| moderate | 17 | 0.76 | 0.65 | 0.88 | 0.88 | 0.53 | 0.70 |
| stealth | 25 | 0.08 | 0.00 | 0.16 | 0.68 | 0.09 | 0.20 |
| takeover | 68 | 0.99 | 0.99 | 1.00 | 0.99 | 0.86 | 0.97 |

**All transactions (includes each customer's first few, before any profile exists)** — 1,500 transactions, 145 fraud

| Decision rule | Precision | Recall | F1 | False-positive rate | Flagged per 1,000 | PR-AUC |
|---|---|---|---|---|---|---|
| ML model alone | 0.505 | 0.703 | 0.588 | 0.074 | 135 | 0.702 |
| System: alerts (HIGH/CRITICAL) | 0.856 | 0.614 | 0.715 | 0.011 | 69 | 0.744 |
| System: review + alerts (MEDIUM+) | 0.437 | 0.759 | 0.554 | 0.105 | 168 | - |

Recall by fraud typology (and why):

| Typology | Cases | ML alone | System alerts | System review+alerts | Rules fired | Mean ML score | Mean system score |
|---|---|---|---|---|---|---|---|
| card_testing | 19 | 0.63 | 0.32 | 0.79 | 0.63 | 0.43 | 0.56 |
| moderate | 21 | 0.71 | 0.57 | 0.81 | 0.71 | 0.51 | 0.65 |
| stealth | 32 | 0.09 | 0.00 | 0.16 | 0.53 | 0.10 | 0.18 |
| takeover | 73 | 0.99 | 0.97 | 1.00 | 0.92 | 0.86 | 0.96 |
