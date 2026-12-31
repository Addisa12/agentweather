"""Deep learning model: one LSTM that predicts all targets 24 hours ahead."""
import numpy as np
import pandas as pd
from tensorflow import keras

WINDOW = 48  # hours of history the network sees
HORIZON = 24
INPUTS = [
    "us_aqi", "pm2_5", "pm10", "temperature_2m", "relative_humidity_2m",
    "precipitation", "uv_index", "wind_speed_10m", "wind_dir_sin",
    "wind_dir_cos", "surface_pressure", "cloud_cover", "hour_sin", "hour_cos",
]
OUTPUTS = [
    "us_aqi", "temperature_2m", "precipitation", "rain",
    "relative_humidity_2m", "uv_index", "wind_speed_10m",
    "wind_dir_sin", "wind_dir_cos",
]

# All nine targets share one network, so it is trained only once per run
_cache = {}


def windows(values):
    """For every row, stack the previous WINDOW hours (past and present only)."""
    padded = np.vstack([np.repeat(values[:1], WINDOW - 1, axis=0), values])
    view = np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=0)
    return view.transpose(0, 2, 1).astype("float32")


def targets(X):
    data = X.assign(rain=(X["precipitation"] > 0).astype(float))
    return data[OUTPUTS].shift(-HORIZON)


def train_network(X):
    keras.utils.set_random_seed(42)
    # Scaling statistics come from training data only
    mean, std = X[INPUTS].mean(), X[INPUTS].std().replace(0, 1)
    y = targets(X)
    y_mean, y_std = y.mean(), y.std().replace(0, 1)

    inputs = windows(((X[INPUTS] - mean) / std).to_numpy())
    outputs = ((y - y_mean) / y_std).to_numpy().astype("float32")
    keep = ~np.isnan(outputs).any(axis=1)  # last 24 rows have no target
    inputs, outputs = inputs[keep], outputs[keep]

    # Early stopping watches the newest 10% of the training period
    cut = int(len(inputs) * 0.9)
    network = keras.Sequential([
        keras.layers.Input((WINDOW, len(INPUTS))),
        keras.layers.LSTM(64),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(len(OUTPUTS)),
    ])
    network.compile(optimizer="adam", loss="mse")
    stop = keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    network.fit(
        inputs[: cut - HORIZON], outputs[: cut - HORIZON],
        validation_data=(inputs[cut:], outputs[cut:]),
        epochs=20, batch_size=256, callbacks=[stop], verbose=2,
    )
    return network, (mean, std, y_mean, y_std)


class LstmModel:
    """Same fit/predict interface as the other models."""

    def __init__(self, target):
        self.target = target

    def fit(self, X, y=None):
        key = ("fit", len(X), X.index[-1])
        if key not in _cache:
            _cache[key] = train_network(X)
        self.network, self.scaling = _cache[key]
        return self

    def predict(self, X):
        mean, std, y_mean, y_std = self.scaling
        scaled = ((X[INPUTS] - mean) / std).to_numpy()
        out = self.network.predict(windows(scaled), batch_size=512, verbose=0)
        column = OUTPUTS.index(self.target)
        return out[:, column] * y_std[self.target] + y_mean[self.target]
