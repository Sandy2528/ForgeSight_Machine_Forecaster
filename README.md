# ForgeSight — Workshop Machine Failure Forecaster

A compact Streamlit predictive-maintenance dashboard with three workspaces:
1. Overview — machine count, reporting count, recorded fault events and forecast risk.
2. Machines & fault history — sensor timeline, recorded component failures and maintenance history.
3. Predictions & inspection — future fault risk, technician-capacity scheduling, model evaluation and operator audit log.

## Important data truth

The included project code does **not** invent machine data. The recommended public benchmark is the Microsoft Azure Predictive Maintenance dataset (100 machines, hourly telemetry over 2015, plus error, maintenance, failure and machine metadata files). It is historical industrial benchmark data, not a live feed from your company.

Download the five CSV files from the dataset source and place them in `data/raw/`:

- `PdM_telemetry.csv`
- `PdM_failures.csv`
- `PdM_maint.csv`
- `PdM_errors.csv`
- `PdM_machines.csv`

Dataset reference: https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance

## Run on Windows PowerShell

```powershell
cd E:\machine_forecaster_updated
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Prediction and safety notes

- Prediction horizon defaults to 24 hours and can be changed.
- Labels are derived from recorded failure event timestamps.
- Features use current and past telemetry only; evaluation is chronological (train/validation/test).
- Validation selects the alert threshold; final test metrics include precision, recall, F1, PR-AUC, false-alert episodes/day and median warning lead time.
- A machine with a recorded historical failure is not automatically described as currently failed. The dashboard distinguishes recorded fault events, risk estimates and telemetry reporting.
- Technician plans are recommendations only. Human inspection and override remain required. No automatic machine control or shutdown is performed.
- Model metrics are meaningful only if the selected dataset has sufficient labelled failure events and the split contains both classes.

## Audit

Operator inspection decisions are appended to `audit_log.csv` with timestamp, selected replay time, horizon and override reason.
