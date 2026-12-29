"""Step 8: naive baseline vs Ridge vs Random Forest, on a time-based split."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VALID_DAYS = 60
TARGETS = [
    "us_aqi", "temperature_2m", "precipitation", "rain",
    "relative_humidity_2m", "uv_index", "wind_speed_10m",
    "wind_dir_sin", "wind_dir_cos",
]


def split(df):
    """Older data trains, the latest 60 days validate, with a 24h gap."""
    df = df.dropna()  # the newest 24 rows have no target yet
    valid_start = df.index.max() - pd.Timedelta(days=VALID_DAYS)
    train = df[df.index < valid_start - pd.Timedelta(hours=24)]
    valid = df[df.index >= valid_start]
    return train, valid


def naive(valid, name):
    """Baseline: the value in 24 hours equals the value right now."""
    if name == "rain":
        return (valid["precipitation"] > 0).astype(float)
    return valid[name]


def keep_in_range(pred, name):
    """Remove impossible values such as negative rain."""
    if name == "rain":
        return np.clip(pred, 0, 1)
    if name == "relative_humidity_2m":
        return np.clip(pred, 0, 100)
    if name.startswith("wind_dir"):
        return pred
    if name == "temperature_2m":
        return pred
    return np.clip(pred, 0, None)


def main():
    df = pd.read_csv("data/features.csv", parse_dates=["time"], index_col="time")
    features = [c for c in df.columns if not c.startswith("target_")]
    train, valid = split(df)
    print(f"Train: {train.index.min()} to {train.index.max()} ({len(train)} rows)")
    print(f"Valid: {valid.index.min()} to {valid.index.max()} ({len(valid)} rows)")

    results = []
    for name in TARGETS:
        print(f"Training {name} ...")
        y_train = train[f"target_{name}"]
        y_valid = valid[f"target_{name}"]
        models = {
            # The scaler is fitted on training data only (no leakage)
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
            "random_forest": RandomForestRegressor(
                n_estimators=100, min_samples_leaf=10, max_features=0.3,
                max_samples=0.5, n_jobs=-1, random_state=42,
            ),
        }
        predictions = {"naive": naive(valid, name)}
        for label, model in models.items():
            model.fit(train[features], y_train)
            predictions[label] = keep_in_range(model.predict(valid[features]), name)

        for label, pred in predictions.items():
            results.append({
                "metric": name,
                "model": label,
                "rmse": np.sqrt(mean_squared_error(y_valid, pred)),
                "mae": mean_absolute_error(y_valid, pred),
                "r2": r2_score(y_valid, pred),
            })

    table = pd.DataFrame(results).round(3)
    Path("reports").mkdir(exist_ok=True)
    table.to_csv("reports/model_results.csv", index=False)
    print("\n" + table.to_string(index=False))


if __name__ == "__main__":
    main()
