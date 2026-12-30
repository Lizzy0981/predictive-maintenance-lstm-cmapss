# ──────────────────────────────────────────────────────────────────────────────
# train.py · Entrenamiento con parada temprana y semilla reproducible
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# ──────────────────────────────────────────────────────────────────────────────
"""Bucle de entrenamiento y utilidades de predicción."""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .model import LSTMRegressor


def set_seed(seed: int) -> None:
    """Fija las semillas para que los resultados sean reproducibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class FitResult:
    """Modelo con el mejor RMSE de validación y su historial."""

    model: LSTMRegressor
    best_val_rmse: float
    history: list[dict] = field(default_factory=list)


def predict(model: nn.Module, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Predice en lotes y devuelve un arreglo NumPy."""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[i : i + batch_size])
            preds.append(model(batch).numpy())
    return np.concatenate(preds)


def fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden_size: int = 64,
    num_layers: int = 1,
    dropout: float = 0.1,
    lr: float = 1e-3,
    epochs: int = 15,
    batch_size: int = 256,
    patience: int = 4,
    seed: int = 42,
) -> FitResult:
    """Entrena la LSTM y conserva los pesos de la mejor época de validación.

    `y_*` debe venir normalizada (RUL / tope) para estabilizar el entrenamiento.
    """
    set_seed(seed)
    model = LSTMRegressor(x_train.shape[-1], hidden_size, num_layers, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train)

    best_rmse, best_state, stale, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt))
        total = 0.0
        for i in range(0, len(xt), batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Evita gradientes explosivos.
            optimizer.step()
            total += loss.item() * len(idx)
        val_rmse = float(np.sqrt(np.mean((predict(model, x_val) - y_val) ** 2)))
        history.append({"epoch": epoch, "train_mse": total / len(xt), "val_rmse": val_rmse})
        if val_rmse < best_rmse - 1e-5:
            best_rmse, best_state, stale = val_rmse, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    return FitResult(model=model, best_val_rmse=best_rmse, history=history)
