### External validation — trained on `synthetic_engineered_transactions_40000.csv`, tested on `external_validation_transactions_20000.csv`

Test file: 20,000 rows evaluated (20,000 in file), 716 fraud (3.58%). Mode: sandbox-trained, thorough (5-fold CV + calibration). Generated 2026-10-05 13:51.

Each model is scored with its OWN stored preprocessor and decision threshold; nothing is re-fitted or re-tuned on the test file.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.290 | 0.9680 | 0.560 | 0.494 | 0.525 | 0.946 | 0.526 |
| Decision Tree | 0.271 | 0.9686 | 0.582 | 0.437 | 0.499 | 0.810 | 0.409 |
| Random Forest | 0.273 | 0.9664 | 0.532 | 0.511 | 0.521 | 0.954 | 0.539 |

**Generalisation: held-out split of the training file vs this external file**

| Model | F1 (train split → external) | ROC-AUC (train split → external) | PR-AUC (train split → external) |
|---|---|---|---|
| Logistic Regression | 0.532 → 0.525 | 0.962 → 0.946 | 0.528 → 0.526 |
| Decision Tree | 0.508 → 0.499 | 0.870 → 0.810 | 0.434 → 0.409 |
| Random Forest | 0.531 → 0.521 | 0.968 → 0.954 | 0.562 → 0.539 |

**Confusion counts on the external file**

| Model | TP | FP | FN | TN |
|---|---|---|---|---|
| Logistic Regression | 354 | 278 | 362 | 19006 |
| Decision Tree | 313 | 225 | 403 | 19059 |
| Random Forest | 366 | 322 | 350 | 18962 |

- Accuracy alone is misleading here: with a heavily imbalanced fraud/legitimate split, a model that always predicts "legitimate" can score a high accuracy while catching zero fraud. Precision, Recall, F1, and PR-AUC — not accuracy — are the metrics that should drive model selection for this project.
