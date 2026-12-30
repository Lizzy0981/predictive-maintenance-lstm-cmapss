# ──────────────────────────────────────────────────────────────────────────────
# explain.py · Explicabilidad (XAI) con SHAP
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# ──────────────────────────────────────────────────────────────────────────────
"""Importancia de cada sensor en las predicciones, con valores SHAP."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
import torch
from torch import nn


class _ColumnOutput(nn.Module):
    """Adapta la salida (lote,) a (lote, 1), formato que exige GradientExplainer."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).unsqueeze(-1)


def sensor_importance(
    model: nn.Module,
    background: np.ndarray,
    samples: np.ndarray,
    features: list[str],
) -> pd.DataFrame:
    """Importancia media |SHAP| por sensor, promediada sobre muestras y tiempo.

    Usa GradientExplainer, que calcula atribuciones a partir de los gradientes
    del modelo respecto a cada entrada.
    """
    wrapped = _ColumnOutput(model).eval()
    explainer = shap.GradientExplainer(wrapped, torch.from_numpy(background))
    values = explainer.shap_values(torch.from_numpy(samples))
    values = np.asarray(values[0] if isinstance(values, list) else values)
    if values.ndim == 4:  # (muestras, tiempo, sensores, salidas) -> quita la salida.
        values = values[..., 0]
    importance = np.abs(values).mean(axis=(0, 1))
    return (
        pd.DataFrame({"sensor": features, "mean_abs_shap": importance})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
