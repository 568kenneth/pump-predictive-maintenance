"""
Feature engineering: rolling statistics, rate-of-change, and normalized
degradation indicators per asset, on top of raw sensor readings.
"""
import pandas as pd
from pathlib import Path

IN = Path(__file__).resolve().parents[1] / "data" / "processed" / "pump_sensor_clean.csv"
OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "pump_features.csv"

SENSOR_COLS = ["temperature", "pressure", "flow_rate", "vibration", "motor_current", "rpm"]
ROLL_WINDOW = 24  # 24-hour rolling window


def add_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("timestamp").copy()
    for col in SENSOR_COLS:
        g[f"{col}_roll_mean"] = g[col].rolling(ROLL_WINDOW, min_periods=1).mean()
        g[f"{col}_roll_std"] = g[col].rolling(ROLL_WINDOW, min_periods=1).std().fillna(0)
        g[f"{col}_rate_of_change"] = g[col].diff().fillna(0)
        # deviation from this asset's own healthy baseline (first 200 hrs assumed healthy)
        baseline = g[col].iloc[:200].mean()
        g[f"{col}_dev_from_baseline"] = g[col] - baseline
    # a simple composite health score: 0 = healthy baseline, higher = more anomalous
    dev_cols = [f"{c}_dev_from_baseline" for c in SENSOR_COLS]
    g["health_score"] = 100 - (g[dev_cols].abs().sum(axis=1)).clip(upper=100)
    return g


def main():
    df = pd.read_csv(IN, parse_dates=["timestamp"])
    # Avoid groupby.apply here -- its handling of the grouping column differs
    # across pandas versions (some drop it, some keep it, 2.2+ needs
    # include_groups=False). Looping per asset sidesteps all of that.
    frames = []
    for asset_id, g in df.groupby("asset_id"):
        g = add_features(g)
        g["asset_id"] = asset_id
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Engineered features -> {OUT} ({df.shape[1]} columns, {len(df):,} rows)")


if __name__ == "__main__":
    main()
