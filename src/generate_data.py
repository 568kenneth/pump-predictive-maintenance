"""
Synthetic Industrial Pump Sensor Data Generator
================================================
Generates realistic multi-asset time-series sensor data with gradual degradation
trends leading up to failure events, plus healthy/noise-only periods.

Why synthetic: public pump datasets rarely contain all of the sensors and failure labels
needed for this project, so the data is simulated. Each failure is preceded by a simple
degradation ramp, so results show that the pipeline works end to end, not how it would
perform on a real plant. A real export with the same column names can replace
`data/raw/pump_sensor_data.csv` and every later step still runs.

Features generated (matches project plan "Features" section):
    temperature, pressure, flow_rate, vibration, motor_current, rpm,
    operating_hours, ambient_temperature
Target:
    failure (0/1) -- label goes to 1 starting N hours before an actual failure
    failure_mode  -- categorical root cause, for context (not modeled directly)
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

N_ASSETS = 12
HOURS_PER_ASSET = 4000          # ~166 days of hourly readings per pump
FAILURE_WINDOW = 48             # hours before failure that we label as "at risk"
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "pump_sensor_data.csv"

FAILURE_MODES = ["bearing_wear", "seal_leak", "cavitation", "motor_overload", "impeller_fouling"]


def simulate_asset(asset_id: int, hours: int) -> pd.DataFrame:
    """Simulate one pump's life: healthy baseline -> optional degradation -> failure."""
    t = np.arange(hours)
    ambient = 25 + 6 * np.sin(2 * np.pi * t / (24 * 30)) + RNG.normal(0, 1.0, hours)

    # baseline healthy signal (asset-specific offsets so pumps aren't identical)
    base_temp = RNG.uniform(55, 65)
    base_pressure = RNG.uniform(4.0, 5.5)
    base_flow = RNG.uniform(80, 110)
    base_vibration = RNG.uniform(1.5, 2.5)
    base_current = RNG.uniform(18, 24)
    base_rpm = RNG.uniform(1450, 1480)

    temperature = base_temp + 0.15 * (ambient - 25) + RNG.normal(0, 0.6, hours)
    pressure = base_pressure + RNG.normal(0, 0.08, hours)
    flow_rate = base_flow + RNG.normal(0, 1.5, hours)
    vibration = base_vibration + RNG.normal(0, 0.12, hours)
    motor_current = base_current + RNG.normal(0, 0.4, hours)
    rpm = base_rpm + RNG.normal(0, 4, hours)

    failure = np.zeros(hours, dtype=int)
    failure_mode = np.array(["none"] * hours, dtype=object)

    # ~65% of assets experience at least one failure event during the window
    will_fail = RNG.random() < 0.65
    if will_fail:
        fail_at = RNG.integers(int(hours * 0.4), hours - 5)
        mode = RNG.choice(FAILURE_MODES)
        degrade_len = RNG.integers(300, 900)  # slow degradation ramp-up
        degrade_start = max(0, fail_at - degrade_len)
        ramp = np.clip((t - degrade_start) / max(1, (fail_at - degrade_start)), 0, 1)
        ramp[t > fail_at] = 0  # degradation resets after the failure/repair event

        if mode == "bearing_wear":
            vibration += ramp * RNG.uniform(3.5, 6.0)
            temperature += ramp * RNG.uniform(8, 14)
        elif mode == "seal_leak":
            pressure -= ramp * RNG.uniform(1.2, 2.0)
            flow_rate -= ramp * RNG.uniform(15, 30)
        elif mode == "cavitation":
            vibration += ramp * RNG.uniform(2.0, 4.0)
            flow_rate -= ramp * RNG.uniform(10, 25)
            pressure -= ramp * RNG.uniform(0.5, 1.2)
        elif mode == "motor_overload":
            motor_current += ramp * RNG.uniform(6, 12)
            temperature += ramp * RNG.uniform(5, 10)
            rpm -= ramp * RNG.uniform(20, 60)
        elif mode == "impeller_fouling":
            flow_rate -= ramp * RNG.uniform(20, 40)
            pressure += ramp * RNG.uniform(0.3, 0.9)
            motor_current += ramp * RNG.uniform(2, 5)

        window_start = max(0, fail_at - FAILURE_WINDOW)
        failure[window_start:fail_at + 1] = 1
        failure_mode[window_start:fail_at + 1] = mode
        failure[fail_at] = 1  # the failure event itself

    operating_hours = t.astype(float)  # cumulative run hours since commissioning

    df = pd.DataFrame({
        "asset_id": f"PUMP-{asset_id:03d}",
        "timestamp": pd.date_range("2024-01-01", periods=hours, freq="h"),
        "temperature": temperature,
        "pressure": pressure,
        "flow_rate": flow_rate,
        "vibration": vibration,
        "motor_current": motor_current,
        "rpm": rpm,
        "operating_hours": operating_hours,
        "ambient_temperature": ambient,
        "failure": failure,
        "failure_mode": failure_mode,
    })

    # inject a bit of missingness / sensor dropout, matching real SCADA data quality
    for col in ["temperature", "pressure", "flow_rate", "vibration", "motor_current", "rpm"]:
        drop_idx = RNG.choice(hours, size=int(hours * 0.004), replace=False)
        df.loc[drop_idx, col] = np.nan

    return df


def main():
    frames = [simulate_asset(i + 1, HOURS_PER_ASSET) for i in range(N_ASSETS)]
    data = pd.concat(frames, ignore_index=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(data):,} rows across {N_ASSETS} assets -> {OUT_PATH}")
    print(f"Failure rate: {data['failure'].mean():.3%}")


if __name__ == "__main__":
    main()
