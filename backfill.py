"""Step 3: download all hourly history (2023 to yesterday) into data/raw.csv."""
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from fetch_test import AIR_URL, AIR_VARS, WEATHER_URL, WEATHER_VARS, fetch

START = date(2023, 1, 1)
OUTPUT = Path("data/raw.csv")

# Rain probability is missing in old data. Our model will learn it
# from the actual precipitation values instead.
weather_vars = [v for v in WEATHER_VARS if v != "precipitation_probability"]
weather_vars += ["surface_pressure", "cloud_cover"]  # helpful extra inputs


def main():
    end = date.today() - timedelta(days=1)
    chunks = []

    # Download one year at a time to keep each request small
    for year in range(START.year, end.year + 1):
        first = max(START, date(year, 1, 1))
        last = min(end, date(year, 12, 31))
        print(f"Downloading {first} to {last} ...")
        weather = fetch(WEATHER_URL, weather_vars, first, last)
        air = fetch(AIR_URL, AIR_VARS, first, last)
        chunks.append(weather.join(air, how="outer"))

    df = pd.concat(chunks).sort_index()

    OUTPUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUTPUT)

    print(f"\nSaved {len(df)} rows to {OUTPUT}")
    print(f"Duplicate timestamps: {df.index.duplicated().sum()}")
    print("Missing values (%):")
    print((df.isna().mean() * 100).round(2).to_string())


if __name__ == "__main__":
    main()
