"""Run the full pipeline end to end: generate -> clean -> features -> EDA -> train -> DB."""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "src/generate_data.py",
    "src/clean_data.py",
    "src/feature_engineering.py",
    "src/eda.py",
    "src/train_models.py",
    "db/init_db.py",
]

for step in STEPS:
    print(f"\n=== Running {step} ===")
    r = subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(r.returncode)

print("\nPipeline complete. Launch the dashboard with:\n  streamlit run dashboard/app.py")
