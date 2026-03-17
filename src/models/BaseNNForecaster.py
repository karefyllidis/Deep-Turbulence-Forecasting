"""Base PyTorch module for turbulence forecasting using neural networks.

---DUMMY CLASS FOR NOW. WILL IMPLEMENT LATER. --- #TODO

"""

import torch
import torch.nn as nn


class BaseNNForecaster(nn.Module):
    """Base class for PyTorch turbulence forecasting models."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict next step(s) from input sequence.

        Args:
            x: Input tensor of shape (batch, seq_len, ...).

        Returns:
            Forecast tensor; shape depends on model (e.g. (batch, horizon, ...)).
        """
        raise NotImplementedError
