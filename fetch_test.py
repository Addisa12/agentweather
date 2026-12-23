python --version"""Step 1: check that Open-Meteo gives us all six metrics, past and recent."""
from datetime import date, timedelta

import pandas as pd
import requests

LAT, LON = 31.5497, 74.3436  # Lahore

WEATHER_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = [
    "temperature_2m", "relative_humidity_2m", "precipitation",
    "precipitation_probability", "uv_index",
    "wind_speed_10m", "wind_direction_10m",
]
AIR_VARS = ["us_aqi", "pm2_5", "pm10", "nitrogen_dioxide", "ozone"]


def fetch(url, variables, start, end):
    """Return an hourly UTC DataFrame for the given date range."""
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(variables),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "UTC",
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    df = pd.DataFrame(response.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time")


def check(label, start, end):
    weather = fetch(WEATHER_URL, WEATHER_VARS, start, end)
    air = fetch(AIR_URL, AIR_VARS, start, end)
    df = weather.join(air, how="outer")
    print(f"\n=== {label}: {start} to {end} | {len(df)} rows ===")
    print("Missing values (%):")
    print((df.isna().mean() * 100).round(1).to_string())
    print(df.tail(3).T.to_string())
    return df


if __name__ == "__main__":
    yesterday = date.today() - timedelta(days=1)
    check("OLD DATA", date(2023, 1, 1), date(2023, 1, 7))
    check("RECENT DATA", yesterday - timedelta(days=6), yesterday)
