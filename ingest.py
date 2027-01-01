"""Step 13: hourly ingestion. Fetch new data, build features, store them.

Uses the same sources as the backfill, so live and history match.
"""
import pandas as pd

from backfill import weather_vars
from feature_store import database, save
from features import add_features, add_targets, fill_gaps
from fetch_test import AIR_URL, AIR_VARS, WEATHER_URL, fetch

LOOKBACK_DAYS = 10  # enough history for lags and rolling averages


def main():
    db = database()
    now = pd.Timestamp.now(tz="UTC").floor("h")

    # If the pipeline was down for a while, go back far enough to fill the hole
    start = now - pd.Timedelta(days=LOOKBACK_DAYS)
    latest = db["raw_observations"].find_one(sort=[("_id", -1)])
    if latest:
        start = min(start, latest["_id"] - pd.Timedelta(days=LOOKBACK_DAYS))

    weather = fetch(WEATHER_URL, weather_vars, start.date(), now.date())
    air = fetch(AIR_URL, AIR_VARS, start.date(), now.date())
    raw = weather.join(air, how="outer").astype(float)

    # The API also returns forecasts for later today. Those are not
    # observations yet, so keep only hours up to now (avoids leakage).
    raw = raw[raw.index <= now]

    features = add_targets(add_features(fill_gaps(raw))).iloc[24:]

    save(raw, "raw_observations", db)
    save(features, "features", db)
    print(f"Ingestion done. Newest hour: {features.index.max()}")
    print(f"Missing raw values in newest hour: {int(raw.iloc[-1].isna().sum())}")


if __name__ == "__main__":
    main()
