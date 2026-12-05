"""Customer churn prediction on the Telco Customer Churn dataset (or any similar CSV).

    python churn.py WA_Fn-UseC_-Telco-Customer-Churn.csv
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load(path, target):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.lower() in {"customerid", "id"}])
    if "TotalCharges" in df:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = df.pop(target)
    y = y.str.strip().map({"Yes": 1, "No": 0}) if y.dtype == object else y
    y = y.astype(int)
    return df, y


def preprocessor(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--target", default="Churn")
    args = p.parse_args()

    X, y = load(args.csv, args.target)
    print(f"{len(X)} customers, churn rate {y.mean():.1%}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "gradient_boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                                            class_weight="balanced", random_state=42),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    best_name, best_auc = None, -1
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor(X)), ("clf", clf)])
        auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        print(f"{name:<20} CV ROC-AUC {auc:.3f}")
        if auc > best_auc:
            best_name, best_auc = name, auc

    model = Pipeline([("prep", preprocessor(X)), ("clf", models[best_name])]).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    print(f"\nBest: {best_name}  |  test ROC-AUC {roc_auc_score(y_test, proba):.3f}")

    # choose the threshold that maximizes F1 instead of blindly using 0.5
    prec, rec, thr = precision_recall_curve(y_test, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    threshold = float(thr[np.argmax(f1[:-1])])
    print(f"Chosen threshold: {threshold:.2f}")
    print(classification_report(y_test, (proba >= threshold).astype(int), digits=3))

    imp = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=42)
    top = pd.Series(imp.importances_mean, index=X_test.columns).sort_values(ascending=False).head(10)
    print("Top drivers of churn (permutation importance):")
    print(top.round(4))

    joblib.dump({"model": model, "threshold": threshold}, "churn_model.joblib")
    print("\nSaved churn_model.joblib")


if __name__ == "__main__":
    main()
