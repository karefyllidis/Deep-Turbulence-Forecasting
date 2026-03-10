"""Base PyTorch module for turbulence forecasting."""

import torch
import torch.nn as nn


class BaseForecaster(nn.Module):
    """Base class for PyTorch turbulence forecasting models."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict next step(s) from input sequence.

        Args:
            x: Input tensor of shape (batch, seq_len, ...).

        Returns:
            Forecast tensor; shape depends on model (e.g. (batch, horizon, ...)).
        """
        raise NotImplementedError
