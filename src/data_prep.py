from pathlib import Path
import numpy as np
import pandas as pd


def load_raw_power_data(csv_path: str | Path) -> pd.DataFrame:
    """Load UCI Household Electric Power Consumption dataset and parse timestamps."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place 'household_power_consumption.txt' inside data/."
        )

    df = pd.read_csv(
        path,
        sep=";",
        na_values=["?"],
        low_memory=False,
    )

    df["timestamp"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")

    numeric_cols = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Global_active_power" in df.columns:
        total_wh = df["Global_active_power"] * (1000.0 / 60.0)
        sub_sum = (
            df[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]]
            .fillna(0.0)
            .sum(axis=1)
        )
        df["unmetered_wh"] = np.clip(total_wh - sub_sum, a_min=0.0, a_max=None)

    return df


def build_hourly_dataset(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Resample minute readings to hourly intervals and engineer time & lag features."""
    agg_map = {
        "Global_active_power": "mean",
        "Global_reactive_power": "mean",
        "Voltage": "mean",
        "Global_intensity": "mean",
        "Sub_metering_1": "sum",
        "Sub_metering_2": "sum",
        "Sub_metering_3": "sum",
        "unmetered_wh": "sum",
    }
    available_agg = {k: v for k, v in agg_map.items() if k in minute_df.columns}
    hourly = minute_df[list(available_agg.keys())].resample("1h").agg(available_agg)

    hourly = hourly.interpolate(method="time", limit=3).dropna(subset=["Global_active_power"])

    hour = hourly.index.hour
    day_of_week = hourly.index.dayofweek
    month = hourly.index.month

    hourly["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    hourly["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    hourly["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    hourly["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    hourly["is_weekend"] = (day_of_week >= 5).astype(int)

    target = hourly["Global_active_power"]
    hourly["lag_1h"] = target.shift(1)
    hourly["lag_24h"] = target.shift(24)
    hourly["rolling_mean_6h"] = target.shift(1).rolling(6, min_periods=3).mean()
    hourly["rolling_std_24h"] = target.shift(1).rolling(24, min_periods=12).std()

    return hourly.dropna()


def build_daily_load_profiles(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Build 24-hour load profile matrix (one row per day) for regime clustering."""
    hourly_power = minute_df["Global_active_power"].resample("1h").mean()
    daily_pivot = (
        hourly_power.groupby([hourly_power.index.normalize(), hourly_power.index.hour])
        .mean()
        .unstack(level=1)
    )

    valid_days = daily_pivot.notna().sum(axis=1) >= 20
    profiles = daily_pivot.loc[valid_days].interpolate(axis=1, limit_direction="both").dropna()
    profiles.columns = [f"h_{int(c):02d}" for c in profiles.columns]
    profiles["daily_mean_kw"] = profiles.mean(axis=1)
    profiles["daily_max_kw"] = profiles.iloc[:, :24].max(axis=1)
    profiles["peak_to_mean_ratio"] = profiles["daily_max_kw"] / (profiles["daily_mean_kw"] + 1e-6)
    return profiles