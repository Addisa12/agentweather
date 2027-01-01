"""Forecast Agent: latest features + current models -> next 24 hours."""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from pymongo import ReplaceOne

from feature_store import database
from registry import MODEL_DIR, REGISTRY
from train import TARGETS, keep_in_range, naive

HISTORY_HOURS = 14 * 24  # LSTM and SARIMAX need some past hours


def latest_features(db):
    docs = list(db["features"].find().sort("_id", -1).limit(HISTORY_HOURS))
    df = pd.DataFrame(docs)
    df["_id"] = pd.to_datetime(df["_id"], utc=True)
    df = df.set_index("_id").rename_axis("time").sort_index()
    return df[[c for c in df.columns if not c.startswith("target_")]].astype(float)


def current_models():
    """Which model the registry marks as current for each target."""
    history = json.loads(REGISTRY.read_text())
    return {e["target"]: e["model"] for e in history if e["is_current"]}


def predict(name, X, labels):
    """Use the current model; fall back to the naive forecast if it fails."""
    try:
        model = joblib.load(MODEL_DIR / f"{name}.joblib")
        columns = getattr(model, "feature_names_in_", X.columns)
        values = model.predict(X[list(columns)])
        return keep_in_range(values, name), labels[name]
    except Exception as error:
        print(f"WARNING: model for {name} failed ({error}). Using naive.")
        return naive(X, name).to_numpy(), "naive_fallback"


def forecast_node(state):
    db = database()
    X = latest_features(db)
    labels = current_models()

    # Each of the last 24 rows predicts one of the next 24 hours
    times = X.index[-24:] + pd.Timedelta(hours=24)
    table = pd.DataFrame(index=times)
    used = {}
    for name in TARGETS:
        values, used[name] = predict(name, X, labels)
        table[name] = np.asarray(values)[-24:]

    # Turn sine and cosine back into a compass direction
    angle = np.degrees(np.arctan2(table["wind_dir_sin"], table["wind_dir_cos"]))
    table["wind_direction"] = angle % 360
    used["wind_direction"] = f"{used['wind_dir_sin']}/{used['wind_dir_cos']}"
    table = table.drop(columns=["wind_dir_sin", "wind_dir_cos"])
    table = table.rename(columns={"rain": "rain_probability"})
    used["rain_probability"] = used.pop("rain")

    # Forecast Ledger: one document per forecast time and metric
    made_from = X.index[-1].to_pydatetime()
    made_at = datetime.now(timezone.utc)
    entries = [
        {
            "_id": f"{made_from.isoformat()}|{time.isoformat()}|{metric}",
            "made_from": made_from,
            "made_at": made_at,
            "time": time.to_pydatetime(),
            "metric": metric,
            "forecast": round(float(table.at[time, metric]), 3),
            "model": used[metric],
        }
        for time in table.index
        for metric in table.columns
    ]
    db["forecast_ledger"].bulk_write(
        [ReplaceOne({"_id": e["_id"]}, e, upsert=True) for e in entries]
    )

    forecast = [
        {"time": time.isoformat(), **{k: round(float(v), 3) for k, v in row.items()}}
        for time, row in table.iterrows()
    ]
    return {"made_from": made_from.isoformat(), "forecast": forecast, "models": used}
