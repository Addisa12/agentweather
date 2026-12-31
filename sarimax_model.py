"""Statistical model: SARIMAX with daily cycle terms, 24 hours ahead."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

ORDER = (2, 0, 1)
warnings.filterwarnings("ignore", module="statsmodels")

HORIZON = 24
FIT_HOURS = 90 * 24  # recent data only, to keep training fast


def calendar(index):
    """Daily cycle terms. These are known in advance, so no leakage."""
    data = {"const": 1.0}
    for k in (1, 2):
        angle = 2 * np.pi * k * index.hour.to_numpy() / 24
        data[f"sin{k}"] = np.sin(angle)
        data[f"cos{k}"] = np.cos(angle)
    return pd.DataFrame(data, index=index)


class SarimaxModel:
    """Same fit/predict interface as the scikit-learn models."""

    def __init__(self, target):
        self.target = target

    def _series(self, X):
        if self.target == "rain":
            return (X["precipitation"] > 0).astype(float)
        return X[self.target].astype(float)

    def _build(self, series):
        return SARIMAX(
            series.to_numpy(), exog=calendar(series.index).to_numpy(), order=ORDER
        )

    def fit(self, X, y=None):
        series = self._series(X).iloc[-FIT_HOURS:]
        self.params = self._build(series).fit(disp=False, maxiter=100).params
        return self

    def predict(self, X):
        """For every row (time t) return the forecast for t + 24h."""
        series = self._series(X)
        result = self._build(series).filter(self.params)
        design = result.model.ssm["design"]
        transition = result.model.ssm["transition"]
        step = design @ np.linalg.matrix_power(transition, HORIZON)
        # Uses only observations up to time t
        stochastic = (step @ result.filtered_state).ravel()
        future = series.index + pd.Timedelta(hours=HORIZON)
        beta = self.params[: calendar(future).shape[1]]
        return stochastic + calendar(future).to_numpy() @ beta
