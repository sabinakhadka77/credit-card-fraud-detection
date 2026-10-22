### demo_transactions.csv  (bank_transactions schema)

1,000 rows, 9.4% fraud. Test split: 200 rows containing **19 fraud cases**. Imbalance handling: class_weight. Mode: thorough. Generated 2026-09-25 09:20.

Test-set results at each model's tuned decision threshold (threshold chosen from out-of-fold training predictions, never from the test set):

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.343 | 0.474 | 0.474 | 0.474 | 0.806 | 0.412 | 0.0722 | 9 | 10 | 10 |
| Decision Tree | 0.304 | 0.750 | 0.474 | 0.581 | 0.727 | 0.446 | 0.0635 | 9 | 3 | 10 |
| Random Forest | 0.280 | 0.455 | 0.526 | 0.488 | 0.896 | 0.593 | 0.0631 | 10 | 12 | 9 |

Cross-validation on the training split (5-fold, mean ± std across folds):

| Model | CV F1 (at 0.5) | CV PR-AUC | CV ROC-AUC | F1 on test at 0.5 |
|---|---|---|---|---|
| Logistic Regression | 0.462 ± 0.072 | 0.634 ± 0.094 | 0.819 ± 0.073 | 0.424 |
| Decision Tree | 0.464 ± 0.040 | 0.567 ± 0.082 | 0.821 ± 0.061 | 0.552 |
| Random Forest | 0.673 ± 0.060 | 0.733 ± 0.044 | 0.893 ± 0.056 | 0.529 |
