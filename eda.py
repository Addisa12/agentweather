"""Step 7: exploratory data analysis. Saves charts into reports/eda/."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save images without opening a window
import matplotlib.pyplot as plt
import pandas as pd

INPUT = "data/raw.csv"
OUTPUT = Path("reports/eda")

METRICS = {
    "us_aqi": "Air Quality Index (US)",
    "temperature_2m": "Temperature (C)",
    "precipitation": "Precipitation (mm)",
    "relative_humidity_2m": "Humidity (%)",
    "uv_index": "UV Index",
    "wind_speed_10m": "Wind speed (km/h)",
    "wind_direction_10m": "Wind direction (degrees)",
}


def metric_chart(df, column, title):
    """Four views of one metric in a single image."""
    series = df[column]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    series.resample("D").mean().plot(ax=axes[0, 0])
    axes[0, 0].set_title("Daily average over time")

    series.groupby(series.index.hour).mean().plot(ax=axes[0, 1], marker="o")
    axes[0, 1].set_title("Average by hour (Pakistan time)")

    series.groupby(series.index.month).mean().plot.bar(ax=axes[1, 0])
    axes[1, 0].set_title("Average by month")

    series.plot.hist(ax=axes[1, 1], bins=40)
    axes[1, 1].set_title("Distribution of values")

    for ax in axes.flat:
        ax.set_xlabel("")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{column}.png", dpi=100)
    plt.close(fig)


def correlation_chart(df):
    """Which variables move together (+1) or in opposite directions (-1)."""
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.colorbar(image)
    fig.tight_layout()
    fig.savefig(OUTPUT / "correlation.png", dpi=100)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT, parse_dates=["time"], index_col="time")
    df = df.tz_convert("Asia/Karachi")

    for column, title in METRICS.items():
        metric_chart(df, column, title)
    correlation_chart(df)
    df.describe().round(2).to_csv(OUTPUT / "summary.csv")

    rain_share = (df["precipitation"] > 0).mean() * 100
    print(df[list(METRICS)].describe().round(1).T.to_string())
    print(f"\nHours with rain: {rain_share:.1f}%")
    print(f"Saved {len(list(OUTPUT.glob('*.png')))} charts to {OUTPUT}")


if __name__ == "__main__":
    main()
