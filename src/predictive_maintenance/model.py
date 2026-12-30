# ──────────────────────────────────────────────────────────────────────────────
# model.py · Regresor LSTM para estimar la vida útil restante (RUL)
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# ──────────────────────────────────────────────────────────────────────────────
"""Arquitectura LSTM: puertas de entrada, olvido y salida sobre la secuencia."""
from __future__ import annotations

import torch
from torch import nn


class LSTMRegressor(nn.Module):
    """LSTM apilada + capa lineal sobre el último paso temporal."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, tiempo, sensores) -> RUL normalizada: (batch,)."""
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)
