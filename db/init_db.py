"""Initialize SQLite DB: assets registry + maintenance history log."""
import sqlite3
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "db" / "pump_pdm.db"
FEATURES = ROOT / "data" / "processed" / "pump_features.csv"

RNG = np.random.default_rng(7)
MAINT_TYPES = ["Scheduled inspection", "Bearing replacement", "Seal replacement",
               "Impeller cleaning", "Motor service", "Vibration analysis"]


def main():
    df = pd.read_csv(FEATURES, parse_dates=["timestamp"])
    assets = sorted(df["asset_id"].unique())

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.executescript("""
    DROP TABLE IF EXISTS assets;
    DROP TABLE IF EXISTS maintenance_history;

    CREATE TABLE assets (
        asset_id TEXT PRIMARY KEY,
        asset_name TEXT,
        location TEXT,
        install_date TEXT,
        pump_type TEXT
    );

    CREATE TABLE maintenance_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        asset_id TEXT,
        maintenance_date TEXT,
        maintenance_type TEXT,
        notes TEXT,
        FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
    );
    """)

    locations = ["Refinery Unit A", "Refinery Unit B", "Gas Plant North", "Utility Bay 1", "Utility Bay 2"]
    pump_types = ["Centrifugal", "Positive Displacement", "Multistage Centrifugal"]

    for i, a in enumerate(assets):
        cur.execute(
            "INSERT INTO assets VALUES (?, ?, ?, ?, ?)",
            (a, f"{a} - {RNG.choice(pump_types)} Pump", RNG.choice(locations),
             (datetime(2019, 1, 1) + timedelta(days=int(RNG.integers(0, 1800)))).strftime("%Y-%m-%d"),
             RNG.choice(pump_types)),
        )
        # a handful of historical maintenance records per asset
        n_events = RNG.integers(3, 8)
        for _ in range(n_events):
            d = datetime(2023, 1, 1) + timedelta(days=int(RNG.integers(0, 550)))
            cur.execute(
                "INSERT INTO maintenance_history (asset_id, maintenance_date, maintenance_type, notes) VALUES (?, ?, ?, ?)",
                (a, d.strftime("%Y-%m-%d"), RNG.choice(MAINT_TYPES), "Routine work order, no anomalies noted."),
            )

    conn.commit()
    conn.close()
    print(f"Initialized {DB_PATH} with {len(assets)} assets and maintenance history.")


if __name__ == "__main__":
    main()
