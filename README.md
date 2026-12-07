# AI-Based Predictive Maintenance for Industrial Pumps

**Status:** Working demonstration on **simulated data**. The pipeline, models and dashboard run end to end; the results show that the method works on simulated degradation, not how it would perform on a real plant.

An end-to-end machine-learning project that predicts pump failure risk from sensor readings: data generation, cleaning, exploratory analysis, feature engineering, model training and comparison, a leave-one-pump-out evaluation, a small SQLite database, and an interactive Streamlit dashboard.

## Engineering problem

Replace fixed-interval maintenance with condition-based maintenance: estimate from live sensor readings whether a pump is entering the period before a failure, so an inspection can be scheduled in time.

## Data (simulated)

- **12 pumps, 4,000 hourly readings each** (48,000 rows) of temperature, pressure, flow rate, vibration, motor current, RPM, operating hours and ambient temperature.
- **The data is simulated** by `src/generate_data.py` with a fixed random seed. Each pump that fails (10 of the 12) follows a degradation ramp of 300 to 900 hours for one of five failure modes (bearing wear, seal leak, cavitation, motor overload, impeller fouling), then fails once. Small sensor dropouts are added.
- **Label:** a reading is "at risk" (1) during the 48 hours before a failure, otherwise 0. About 1 % of readings are at risk.
- The pump locations, types and maintenance history shown in the dashboard are **invented placeholders** (`db/init_db.py`).
- To use real data, save a file with the same columns as `data/raw/pump_sensor_data.csv` and skip the generation step.

## Method

1. **Clean:** mark physically impossible values as missing and interpolate short sensor dropouts per pump.
2. **Explore:** class balance, sensor distributions, correlations and an example degradation trend (`reports/figures/`).
3. **Features:** 24-hour rolling mean and standard deviation, hour-to-hour change, deviation from each pump's own early baseline, and a simple health score.
4. **Models:** logistic regression, random forest and XGBoost (all with class weighting for the rare failures), plus an isolation forest trained only on healthy data.
5. **Validation:** the held-out sets contain **whole pumps**, never rows from a pump the model trained on, to avoid leaking a pump's own history into its test data.

## Results

### Main split (3 held-out pumps: PUMP-001, PUMP-007, PUMP-008)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic regression | 0.175 | 1.000 | 0.298 | 0.992 |
| Random forest | 0.162 | 0.238 | 0.193 | 0.898 |
| XGBoost | 0.190 | 0.333 | 0.242 | 0.958 |
| Isolation forest | 0.188 | 0.660 | 0.293 | n/a |

Accuracy is 94 to 98 % for every model, but it is not meaningful here because about 99 % of readings are normal. These 3 pumps contain only **3 failure events**, so the table cannot reliably rank the models.

### Leave-one-pump-out (every failing pump held out once, 10 events)

| Model | Precision (mean) | Recall (mean) | ROC-AUC | PR-AUC | Failures with an alert in the 48 h window |
|---|---|---|---|---|---|
| Logistic regression | 0.127 | 0.600 | 0.999 | 0.937 | 6 of 10 |
| Random forest | 0.118 | 0.078 | 0.988 | 0.619 | 2 of 10 |
| XGBoost | 0.418 | 0.263 | 0.985 | 0.541 | 6 of 10 |

![Degradation example](reports/figures/degradation_trend_example.png)

## Dashboard preview

The Streamlit dashboard shows each pump's health score, failure score, sensor trends, maintenance alerts and a ranked asset list. Because the sensor stream is pre-recorded, a **replay slider** (or a link such as `?hour=3650`) moves back in time so you can watch the risk build up before a failure. The screenshot below is PUMP-001 at hour 3650, inside its 48-hour at-risk window (shaded red), where the model raises a high alert.

![Dashboard replay before a failure](reports/figures/dashboard_replay_before_failure.png)

The pump locations and maintenance history in this view are invented placeholders, and the scores for pumps the model trained on are optimistic.

## What the results mean

- **The models rank risk very well.** Logistic regression has ROC-AUC 0.999 and PR-AUC 0.94 across the 10 held-out pumps: the readings just before a failure get higher scores than normal readings. That is expected, because the simulation uses smooth, steady drifts.
- **The fixed 0.5 alert threshold does not transfer between pumps.** For logistic regression it raised alerts in the risk window for 6 of the 10 pumps and none at all for the other 4, even though its ranking was nearly perfect for every pump. Each pump has its own baseline, so one global threshold is the weak point, not the model's ability to separate healthy from degrading data.
- **Precision is low partly by design of the label.** Drift starts hundreds of hours before the 48-hour at-risk window (see the figure), so alerts raised earlier count as false alarms even though the pump really is degrading. Logistic regression raised on average 138 alert hours outside the window per pump.
- **The "best model" saved for the dashboard is chosen by F1 on the 3-pump split**, which is a weak basis because it rests on 3 events. The leave-one-pump-out table is the better evidence.

## Limitations

- Simulated data with simple, smooth degradation. Real plants have noisier, messier signals, several operating regimes, and sparse, inconsistent failure records.
- Only 12 pumps and at most one failure each, so every result is based on very few events.
- The dashboard shows all 12 pumps, but only 3 were held out from training, so risk scores for the others are optimistic.
- Probabilities from class-weighted models are not calibrated, so the dashboard's percentages are scores, not true probabilities.
- Not done yet: per-pump or lead-time-aware thresholds, calibration, and a label that covers the full degradation period.

## Repository structure

```
pump-predictive-maintenance/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── run_pipeline.py          # runs the six steps below in order
├── src/
│   ├── generate_data.py     # simulate the sensor data
│   ├── clean_data.py
│   ├── eda.py               # figures
│   ├── feature_engineering.py
│   ├── train_models.py      # main train/test split and model comparison
│   └── evaluate_by_pump.py  # leave-one-pump-out evaluation (about 3 minutes)
├── db/init_db.py            # builds the SQLite database with placeholder asset data
├── dashboard/app.py         # Streamlit dashboard
└── reports/                 # figures, metrics and evaluation tables
```

Data, trained models and the database are generated by the pipeline and are not stored in the repository.

## How to run

```bash
git clone https://github.com/568kenneth/pump-predictive-maintenance.git
cd pump-predictive-maintenance
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py              # about 30 seconds: data, features, figures, models, database
python src/evaluate_by_pump.py      # about 3 minutes: leave-one-pump-out evaluation
streamlit run dashboard/app.py      # opens the dashboard; add ?hour=3650 to the address to replay a failure
```

Fixed random seeds are used. A clean re-run reproduced the main-split results (small differences of about 0.01 in F1 appear between library versions).

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, seaborn, Plotly, Streamlit, SQLite.

## Licence

MIT (see `LICENSE`). All data in this project is simulated, so no third-party data licence applies.

## Author

Eburison Kenneth, BSc Petroleum Engineering, KNUST.
