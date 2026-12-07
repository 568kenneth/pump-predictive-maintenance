"""Leave-one-pump-out evaluation.

Why this exists
---------------
The main training script holds out only 3 of the 12 pumps, and each pump has exactly one
failure event, so its test metrics describe just 3 events. That is too little to rank models.
Here every pump with a failure is held out once while the model trains on the other 11, which
gives one result per failure event and shows how much the results vary between pumps.

Run after the main pipeline:  python src/evaluate_by_pump.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "data" / "processed" / "pump_features.csv"
OUTPUT_PATH = ROOT / "reports" / "leave_one_pump_out.csv"
SUMMARY_PATH = ROOT / "reports" / "leave_one_pump_out_summary.csv"

NON_FEATURE_COLUMNS = ["asset_id", "timestamp", "failure", "failure_mode"]
ALERT_THRESHOLD = 0.5      # same default threshold as the main script, so the two are comparable
RANDOM_SEED = 42


# ---------------------------------------------------------------- models
def build_models(positive_weight: float) -> dict:
    """Return fresh, untrained models (same settings as src/train_models.py)."""
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),                       # scaling is needed for logistic regression
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced_subsample",
            random_state=RANDOM_SEED, n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.08,
            scale_pos_weight=positive_weight, eval_metric="logloss",
            random_state=RANDOM_SEED, n_jobs=-1,
        ),
    }


# ---------------------------------------------------------------- evaluation
def score_held_out_pump(true_labels: pd.Series, probabilities: np.ndarray) -> dict:
    """Metrics for one held-out pump, at the fixed alert threshold."""
    predicted = (probabilities >= ALERT_THRESHOLD).astype(int)
    at_risk = true_labels.to_numpy() == 1
    return {
        "precision": precision_score(true_labels, predicted, zero_division=0),
        "recall": recall_score(true_labels, predicted, zero_division=0),
        "roc_auc": roc_auc_score(true_labels, probabilities),
        "pr_auc": average_precision_score(true_labels, probabilities),
        # event-level view: did the model raise at least one alert inside the 48-hour at-risk window?
        "alert_in_risk_window": bool(predicted[at_risk].any()),
        # alerts raised outside the window; some of these may be real early degradation
        "alert_hours_outside_window": int(predicted[~at_risk].sum()),
    }


def leave_one_pump_out(features: pd.DataFrame) -> pd.DataFrame:
    """Hold out each pump that has a failure in turn and score every model on it."""
    feature_columns = [c for c in features.columns if c not in NON_FEATURE_COLUMNS]
    pumps_with_failure = sorted(features.loc[features["failure"] == 1, "asset_id"].unique())
    if not pumps_with_failure:
        raise ValueError("No pump has a failure label, so there is nothing to evaluate.")

    rows = []
    for held_out_pump in pumps_with_failure:
        train = features[features["asset_id"] != held_out_pump]
        test = features[features["asset_id"] == held_out_pump]
        positive_weight = (train["failure"] == 0).sum() / max(1, (train["failure"] == 1).sum())

        for model_name, model in build_models(positive_weight).items():
            model.fit(train[feature_columns], train["failure"])
            probabilities = model.predict_proba(test[feature_columns])[:, 1]
            rows.append({"held_out_pump": held_out_pump, "model": model_name,
                         **score_held_out_pump(test["failure"], probabilities)})
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread over the held-out pumps, one row per model."""
    summary = results.groupby("model").agg(
        pumps=("held_out_pump", "nunique"),
        precision_mean=("precision", "mean"), precision_std=("precision", "std"),
        recall_mean=("recall", "mean"), recall_std=("recall", "std"),
        roc_auc_mean=("roc_auc", "mean"), pr_auc_mean=("pr_auc", "mean"),
        failures_with_alert=("alert_in_risk_window", "sum"),
        alert_hours_outside_window_mean=("alert_hours_outside_window", "mean"),
    )
    return summary.round(3)


def main() -> None:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"{FEATURES_PATH} not found. Run `python run_pipeline.py` first.")
    features = pd.read_csv(FEATURES_PATH, parse_dates=["timestamp"])
    results = leave_one_pump_out(features)
    summary = summarise(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.round(3).to_csv(OUTPUT_PATH, index=False)
    summary.to_csv(SUMMARY_PATH)
    print(summary.to_string())
    print(f"\nSaved per-pump results to {OUTPUT_PATH} and the summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
