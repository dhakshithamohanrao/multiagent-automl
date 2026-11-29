# Report: upload_608f84b166

**Goal:** predict the target column  
**Target column:** target  
**Predicted class (1):** `target = 1`. Scores, rare-class recall and the explanation all refer to this class.  
**Best model:** random_forest

## Data profile

- Rows (training split): 90
- Duplicate rows: 0
- Class balance: {'0': 0.5, '1': 0.5}

## Columns dropped

- `followup_score`: dropped by critic: single_feature_leakage {'followup_score': 1.0}

## Decisions

1. drop_columns ['followup_score'] [critic]: critic: single_feature_leakage {'followup_score': 1.0}
2. add_features  [llm]: Adding simple extra features from numeric columns can improve model performance.
3. tune_more  [llm]: Models can be tuned further to improve performance.
4. tune_more  [llm]: More tuning trials can help optimize the models further.
5. finish  [llm]: No further actions are likely to significantly improve the model performance.

## Models compared (validation)

| Model | ROC-AUC | F1 | Balanced acc. | Rare-class recall |
|---|---|---|---|---|
| logistic_regression | 0.6978 | 0.5600 | 0.6333 | 0.4667 |
| random_forest | 0.7467 | 0.6923 | 0.7333 | 0.6000 |
| xgboost | 0.6444 | 0.4444 | 0.5000 | 0.4000 |
| lightgbm | 0.6867 | 0.5926 | 0.6333 | 0.5333 |

**Final score on the locked test set (ROC-AUC): 0.8756**

## Critic

Verdict: approve (llm): There are no flags, so the model work is accepted.

## Explanation

The feature plas influences the prediction with a 26% share of the model's influence, where higher values push the prediction up. The mass feature accounts for 21% of the model's influence and is associated with pushing the prediction up when its values are higher. Similarly, the feature plas_minus_mass holds a 21% share of the model's influence, with higher values pushing the prediction up. The feature plas_minus_age contributes a 10% share of the model's influence, where higher values push the prediction up. Finally, age accounts for 9% of the model's influence, with higher values pushing the prediction up.

Top features: plas (26%), mass (21%), plas_minus_mass (21%), plas_minus_age (10%), age (9%)
