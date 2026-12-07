"""
Model training: Random Forest, XGBoost, Logistic Regression classifiers for
failure prediction, plus an Isolation Forest for unsupervised anomaly detection.
Split is asset-wise (not random) so pumps in the test set are entirely unseen,
which is the realistic way to validate predictive maintenance models.
"""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report,
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "data" / "processed" / "pump_features.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

DROP_COLS = ["asset_id", "timestamp", "failure", "failure_mode"]


def asset_wise_split(df, test_frac=0.25, seed=42):
    assets = np.array(df["asset_id"].unique(), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(assets)
    n_test = max(1, int(len(assets) * test_frac))
    test_assets = set(assets[:n_test])
    train = df[~df["asset_id"].isin(test_assets)]
    test = df[df["asset_id"].isin(test_assets)]
    return train, test, sorted(test_assets)


def main():
    df = pd.read_csv(IN, parse_dates=["timestamp"])
    feature_cols = [c for c in df.columns if c not in DROP_COLS]

    train, test, test_assets = asset_wise_split(df)
    X_train, y_train = train[feature_cols], train["failure"]
    X_test, y_test = test[feature_cols], test["failure"]

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    # --- Logistic Regression (needs scaled features + class weighting for imbalance) ---
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(X_train_s, y_train)
    results["logistic_regression"] = eval_model(lr, X_test_s, y_test, proba_from_scaled=True)
    joblib.dump(lr, MODEL_DIR / "logistic_regression.joblib")

    # --- Random Forest ---
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, class_weight="balanced_subsample",
        random_state=42, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    results["random_forest"] = eval_model(rf, X_test, y_test)
    joblib.dump(rf, MODEL_DIR / "random_forest.joblib")

    # --- XGBoost ---
    pos_weight = (y_train == 0).sum() / max(1, (y_train == 1).sum())
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.08,
        scale_pos_weight=pos_weight, eval_metric="logloss",
        random_state=42, n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    results["xgboost"] = eval_model(xgb, X_test, y_test)
    joblib.dump(xgb, MODEL_DIR / "xgboost.joblib")

    # --- Isolation Forest (unsupervised anomaly detection, trained on healthy data only) ---
    healthy_train = X_train[y_train == 0]
    iso = IsolationForest(n_estimators=300, contamination=0.02, random_state=42)
    iso.fit(healthy_train)
    iso_pred = (iso.predict(X_test) == -1).astype(int)  # -1 = anomaly -> treat as "failure risk"
    results["isolation_forest"] = {
        "accuracy": accuracy_score(y_test, iso_pred),
        "precision": precision_score(y_test, iso_pred, zero_division=0),
        "recall": recall_score(y_test, iso_pred, zero_division=0),
        "f1": f1_score(y_test, iso_pred, zero_division=0),
        "roc_auc": None,  # no continuous score comparable across models here
        "confusion_matrix": confusion_matrix(y_test, iso_pred).tolist(),
    }
    joblib.dump(iso, MODEL_DIR / "isolation_forest.joblib")

    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump(feature_cols, MODEL_DIR / "feature_cols.joblib")

    with open(REPORT_DIR / "model_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    best = max(
        [k for k in results if k != "isolation_forest"],
        key=lambda k: results[k]["f1"],
    )
    with open(MODEL_DIR / "best_model.txt", "w") as f:
        f.write(best)

    print(f"Held-out assets (unseen pumps): {test_assets}")
    for name, m in results.items():
        auc = f"{m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "n/a"
        print(f"{name:20s} acc={m['accuracy']:.3f} prec={m['precision']:.3f} "
              f"rec={m['recall']:.3f} f1={m['f1']:.3f} auc={auc}")
    print(f"Best model by F1: {best}")


def eval_model(model, X_test, y_test, proba_from_scaled=False):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "classification_report": classification_report(y_test, pred, zero_division=0, output_dict=True),
    }


if __name__ == "__main__":
    main()
