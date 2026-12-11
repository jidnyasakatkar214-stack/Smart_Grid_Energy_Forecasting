# Smart Grid Building Energy & Load Regime Modeling

End-to-end Python pipeline for discovering daily household electricity load regimes and forecasting hourly active power demand using the **UCI Individual Household Electric Power Consumption** dataset (2006–2010).

## Project Structure

- `data/` — Raw UCI dataset (`household_power_consumption.txt`, excluded from Git via `.gitignore`)
- `src/data_prep.py` — Loads raw minute-level readings, engineers hourly lag/rolling/cyclical time features, and builds 24-hour daily load profiles
- `src/clustering.py` — Discovers daily load regimes (`KMeans`, `GMM`, `DBSCAN`) with 2D projections and maps regimes back to hourly timestamps
- `src/modeling.py` — Trains and evaluates chronological hourly forecasts (`Ridge`, `HistGradientBoosting`, `RandomForest`) overall and per load regime
- `src/plots.py` — Generates clustering and forecasting diagnostic charts
- `main.py` — Runs the full pipeline end-to-end and exports CSV summaries and PNG visualizations to `outputs/`
- `notebooks/` — Exploratory analysis notebooks
- `outputs/` — Generated metrics CSVs and diagnostic plots

## Setup & Usage

1. Download the **Individual Household Electric Power Consumption** dataset from the UCI Machine Learning Repository and place `household_power_consumption.txt` inside `data/`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
