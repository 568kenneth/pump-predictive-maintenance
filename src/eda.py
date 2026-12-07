"""EDA: distribution, correlation, and failure-window trend plots saved to reports/figures."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

IN = Path(__file__).resolve().parents[1] / "data" / "processed" / "pump_sensor_clean.csv"
FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
SENSOR_COLS = ["temperature", "pressure", "flow_rate", "vibration", "motor_current", "rpm"]

sns.set_theme(style="whitegrid")


def main():
    df = pd.read_csv(IN, parse_dates=["timestamp"])
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. class balance
    plt.figure(figsize=(4, 4))
    df["failure"].value_counts().plot(kind="bar", color=["#2e7d32", "#c62828"])
    plt.title("Class balance: normal (0) vs at-risk/failure (1)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_balance.png", dpi=120)
    plt.close()

    # 2. sensor distributions by class
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flat, SENSOR_COLS):
        sns.kdeplot(df[df.failure == 0][col], ax=ax, label="normal", fill=True)
        sns.kdeplot(df[df.failure == 1][col], ax=ax, label="at-risk", fill=True)
        ax.set_title(col)
        ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sensor_distributions.png", dpi=120)
    plt.close()

    # 3. correlation heatmap
    plt.figure(figsize=(7, 6))
    corr = df[SENSOR_COLS + ["operating_hours", "failure"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature correlation")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "correlation_heatmap.png", dpi=120)
    plt.close()

    # 4. example degradation trend for one asset that failed
    failed_assets = df[df.failure == 1]["asset_id"].unique()
    if len(failed_assets):
        a = failed_assets[0]
        sub = df[df.asset_id == a].tail(600)
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        for ax, col in zip(axes, ["vibration", "temperature", "flow_rate"]):
            ax.plot(sub["timestamp"], sub[col])
            at_risk = sub[sub.failure == 1]
            ax.scatter(at_risk["timestamp"], at_risk[col], color="red", s=8, label="at-risk window")
            ax.set_ylabel(col)
            ax.legend(loc="upper left")
        axes[0].set_title(f"Degradation trend before failure: {a}")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "degradation_trend_example.png", dpi=120)
        plt.close()

    print(f"Saved EDA figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
