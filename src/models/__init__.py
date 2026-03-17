"""Models for turbulence forecasting (PyTorch and XGBoost)."""

from .BaseNNForecaster import BaseNNForecaster
from .XGBoostForecaster import XGBoostForecaster

__all__ = ["BaseNNForecaster", "XGBoostForecaster"]
