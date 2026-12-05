# Customer Churn Prediction

Predict which customers are likely to cancel, and explain why. A complete tabular-ML workflow on the public **Telco Customer Churn** dataset (IBM sample data, available on Kaggle).

## Workflow
- **Preprocessing pipeline**: median imputation + scaling for numeric columns, one-hot encoding for categorical columns (ColumnTransformer, so there is no train/test leakage)
- **Model selection**: logistic regression vs histogram gradient boosting, 5-fold stratified CV on ROC-AUC
- **Class imbalance** handled with class weights
- **Threshold tuning**: picks the probability cut-off that maximizes F1 rather than defaulting to 0.5
- **Explainability**: permutation importance shows the top churn drivers (typically contract type, tenure and monthly charges)

## Run
```bash
pip install -r requirements.txt
python churn.py WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Works with any CSV that has a Yes/No target column: python churn.py data.csv --target Churn

## Roadmap
- [ ] SHAP explanations per customer
- [ ] Cost-sensitive threshold (retention offer cost vs lost revenue)
- [ ] Serve with FastAPI (see my fastapi-model-serving repo)
