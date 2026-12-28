"""Step 6: turn data/raw.csv into model features and 24h-ahead targets.

Leakage rule: every feature uses only the current hour or earlier.
Only the target columns look into the future.
"""
import numpy as np
import pandas as pd

INPUT = "data/raw.csv"
OUTPUT = "data/features.csv"
HORIZON = 24  # hours ahead

# Columns that get lag, rolling and change features
METRICS = [
    "us_aqi", "temperature_2m", "precipitation", "relative_humidity_2m",
    "uv_index", "wind_speed_10m", "wind_dir_sin", "wind_dir_cos",
]


def fill_gaps(df):
    """Imputation using past values only."""
    # One row for every hour, so that shift(24) really means 24 hours
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    df.index.name = "time"
    # Short gaps (up to 3 hours): repeat the last known value
    df = df.ffill(limit=3)
    # Longer gaps: use the same hour from previous days
    for _ in range(7):
        df = df.fillna(df.shift(24))
    return df


def add_features(df):
    df = df.copy()

    # Wind direction is a circle: 359 and 1 degrees are neighbours
    radians = np.deg2rad(df["wind_direction_10m"])
    df["wind_dir_sin"] = np.sin(radians)
    df["wind_dir_cos"] = np.cos(radians)

    # Calendar features (time is UTC)
    df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    df["month"] = df.index.month
    df["day_of_week"] = df.index.day_of_week

    new = {}
    for col in METRICS:
        for lag in (1, 3, 24):
            new[f"{col}_lag{lag}"] = df[col].shift(lag)
        for window in (6, 24):
            new[f"{col}_mean{window}"] = df[col].rolling(window).mean()
        new[f"{col}_change1"] = df[col].diff()
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def add_targets(df):
    new = {f"target_{col}": df[col].shift(-HORIZON) for col in METRICS}
    rain = new["target_precipitation"]
    # 1 = it rained, 0 = dry, empty = future not known yet
    new["target_rain"] = (rain > 0).astype(float).where(rain.notna())
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def main():
    raw = pd.read_csv(INPUT, parse_dates=["time"], index_col="time")
    df = add_targets(add_features(fill_gaps(raw)))
    df = df.iloc[24:]  # the first 24 hours have no full history
    df.to_csv(OUTPUT)

    features = [c for c in df.columns if not c.startswith("target_")]
    print(f"Rows: {len(df)}")
    print(f"Feature columns: {len(features)}")
    print(f"Target columns: {len(df.columns) - len(features)}")
    print(f"Missing values in features: {df[features].isna().sum().sum()}")
    print(f"Rows without target: {df['target_us_aqi'].isna().sum()}")

    # Leakage check: today's target must equal tomorrow's actual value
    ok = np.allclose(
        df["target_temperature_2m"].iloc[:-HORIZON],
        df["temperature_2m"].iloc[HORIZON:],
    )
    print(f"Target check passed: {ok}")


if __name__ == "__main__":
    main()
