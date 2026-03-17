"""XGBoost-based forecaster for turbulence (sequence → next step or horizon).

Use this for tabular/vector inputs. If you use 2D slices from Turbulence2DSliceDataset,
flatten or aggregate (e.g. spatial mean, patches) to get feature vectors before fit/predict.


---DUMMY CLASS FOR NOW. WILL IMPLEMENT LATER. --- #TODO

"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np


class XGBoostForecaster:
    """XGBoost model for turbulence forecasting (sklearn-style fit/predict)."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        **kwargs,
    ):
        """Initialize XGBoost regressor. Pass extra kwargs to the underlying regressor."""
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self._extra_kwargs = kwargs
        self._model = None

    def _get_model(self):
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("Install xgboost: pip install xgboost") from None
        if self._model is None:
            self._model = xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                **self._extra_kwargs,
            )
        return self._model

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **fit_params,
    ) -> "XGBoostForecaster":
        """Fit on feature matrix X and targets y. X shape (n_samples, n_features), y (n_samples,) or (n_samples, n_targets)."""
        model = self._get_model()
        model.fit(X, y, **fit_params)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict for feature matrix X, shape (n_samples, n_features)."""
        model = self._get_model()
        return model.predict(X)

    def __repr__(self) -> str:
        return (
            f"XGBoostForecaster(n_estimators={self.n_estimators}, "
            f"max_depth={self.max_depth}, learning_rate={self.learning_rate})"
        )
