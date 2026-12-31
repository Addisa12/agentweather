"""Step 9: model registry stored in the repository (models/ folder).

A new model replaces the current one only if it has a lower RMSE
on the same validation period.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lstm_model import LstmModel
from sarimax_model import SarimaxModel
from train import TARGETS, keep_in_range, naive, split

MODEL_DIR = Path("models")
REGISTRY = MODEL_DIR / "registry.json"


def make_models(name):
    return {
        "sarimax": SarimaxModel(name),
        "lstm": LstmModel(name),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "random_forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=10, max_features=0.3,
            max_samples=0.5, n_jobs=-1, random_state=42,
        ),
    }


def score(model, valid, features, name):
    pred = keep_in_range(model.predict(valid[features]), name)
    actual = valid[f"target_{name}"]
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(actual, pred))), 4),
        "mae": round(float(mean_absolute_error(actual, pred)), 4),
        "r2": round(float(r2_score(actual, pred)), 4),
    }


def main():
    df = pd.read_csv("data/features.csv", parse_dates=["time"], index_col="time")
    features = [c for c in df.columns if not c.startswith("target_")]
    train, valid = split(df)

    MODEL_DIR.mkdir(exist_ok=True)
    history = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else []

    comparison = []
    for name in TARGETS:
        # 1. Train the candidates and keep the best one (the challenger)
        candidates = []
        for label, model in make_models(name).items():
            model.fit(train[features], train[f"target_{name}"])
            result = score(model, valid, features, name)
            candidates.append((result, label, model))
            comparison.append({"metric": name, "model": label, **result})

        # Naive baseline, for the comparison report
        actual = valid[f"target_{name}"]
        guess = naive(valid, name)
        comparison.append({
            "metric": name,
            "model": "naive",
            "rmse": round(float(np.sqrt(mean_squared_error(actual, guess))), 4),
            "mae": round(float(mean_absolute_error(actual, guess)), 4),
            "r2": round(float(r2_score(actual, guess)), 4),
        })
        scores, label, model = min(candidates, key=lambda c: c[0]["rmse"])

        # 2. Re-score the current model on the same validation data
        path = MODEL_DIR / f"{name}.joblib"
        old_rmse = None
        if path.exists():
            old_rmse = score(joblib.load(path), valid, features, name)["rmse"]
        promote = old_rmse is None or scores["rmse"] < old_rmse

        # 3. Save the model only if it wins, but log every attempt
        if promote:
            joblib.dump(model, path, compress=3)
            for entry in history:
                if entry["target"] == name:
                    entry["is_current"] = False

        history.append({
            "target": name,
            "model": label,
            **scores,
            "previous_rmse": old_rmse,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "train_start": str(train.index.min()),
            "train_end": str(train.index.max()),
            "valid_start": str(valid.index.min()),
            "valid_end": str(valid.index.max()),
            "sklearn_version": sklearn.__version__,
            "is_current": promote,
        })
        status = "PROMOTED" if promote else "kept old model"
        print(f"{name:22s} {label:14s} RMSE {scores['rmse']:<8} {status}")

    REGISTRY.write_text(json.dumps(history, indent=2))
    Path("reports").mkdir(exist_ok=True)
    pd.DataFrame(comparison).to_csv("reports/model_comparison.csv", index=False)
    size = sum(p.stat().st_size for p in MODEL_DIR.glob("*.joblib")) / 1e6
    print(f"\nSaved in {MODEL_DIR}/ ({size:.1f} MB)")


if __name__ == "__main__":
    main()
