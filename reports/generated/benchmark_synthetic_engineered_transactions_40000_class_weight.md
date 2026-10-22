### synthetic_engineered_transactions_40000.csv  (engineered_transactions schema)

40,000 rows, 2.467% fraud. Test split: 8,000 rows containing **197 fraud cases**. Imbalance handling: class_weight. Mode: thorough. Generated 2026-09-25 14:28.

Test-set results at each model's tuned decision threshold (threshold chosen from out-of-fold training predictions, never from the test set):

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.290 | 0.500 | 0.569 | 0.532 | 0.962 | 0.528 | 0.0154 | 112 | 112 | 85 |
| Decision Tree | 0.271 | 0.502 | 0.513 | 0.508 | 0.870 | 0.434 | 0.0166 | 101 | 100 | 96 |
| Random Forest | 0.273 | 0.474 | 0.604 | 0.531 | 0.968 | 0.562 | 0.0152 | 119 | 132 | 78 |

Cross-validation on the training split (5-fold, mean ± std across folds):

| Model | CV F1 (at 0.5) | CV PR-AUC | CV ROC-AUC | F1 on test at 0.5 |
|---|---|---|---|---|
| Logistic Regression | 0.288 ± 0.003 | 0.530 ± 0.039 | 0.959 ± 0.009 | 0.419 |
| Decision Tree | 0.373 ± 0.017 | 0.437 ± 0.053 | 0.767 ± 0.028 | 0.418 |
| Random Forest | 0.517 ± 0.031 | 0.563 ± 0.064 | 0.965 ± 0.005 | 0.497 |
