"""Cleaning: handle missing sensor readings, sort by asset/time, clip physical outliers."""
import pandas as pd
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "pump_sensor_data.csv"
OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "pump_sensor_clean.csv"

SENSOR_COLS = ["temperature", "pressure", "flow_rate", "vibration", "motor_current", "rpm"]

# physically plausible ranges -- values outside these are treated as sensor faults, not real readings
PLAUSIBLE = {
    "temperature": (0, 150),
    "pressure": (0, 15),
    "flow_rate": (0, 250),
    "vibration": (0, 20),
    "motor_current": (0, 60),
    "rpm": (0, 3600),
}


def main():
    df = pd.read_csv(RAW, parse_dates=["timestamp"])
    df = df.sort_values(["asset_id", "timestamp"]).reset_index(drop=True)

    # clip out-of-range sensor faults to NaN, then forward/backward fill per asset
    for col, (lo, hi) in PLAUSIBLE.items():
        df.loc[(df[col] < lo) | (df[col] > hi), col] = pd.NA

    df[SENSOR_COLS] = (
        df.groupby("asset_id")[SENSOR_COLS]
        .apply(lambda g: g.interpolate(limit_direction="both"))
        .reset_index(drop=True)
    )

    before = len(df)
    df = df.dropna(subset=SENSOR_COLS)
    dropped = before - len(df)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Cleaned data: {len(df):,} rows ({dropped} dropped as unrecoverable) -> {OUT}")


if __name__ == "__main__":
    main()
