# ──────────────────────────────────────────────────────────────────────────────
# tune.py · Grid Search de hiperparámetros
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# ──────────────────────────────────────────────────────────────────────────────
"""Búsqueda exhaustiva: prueba TODAS las combinaciones de la rejilla."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from .train import FitResult, fit

DEFAULT_GRID = {
    "hidden_size": [32, 64],
    "num_layers": [1, 2],
    "lr": [1e-3, 3e-3],
}


def grid_search(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    grid: dict | None = None,
    **fit_kwargs,
) -> tuple[pd.DataFrame, dict, FitResult]:
    """Evalúa cada combinación y devuelve (tabla, mejores parámetros, mejor modelo).

    El costo crece de forma multiplicativa con cada hiperparámetro nuevo:
    una rejilla de 2×2×2 requiere entrenar 8 modelos.
    """
    combos = list(ParameterGrid(grid or DEFAULT_GRID))
    rows, best = [], None
    for i, params in enumerate(combos, 1):
        start = time.time()
        result = fit(x_train, y_train, x_val, y_val, **params, **fit_kwargs)
        rows.append({**params, "val_rmse": result.best_val_rmse,
                     "epochs": len(result.history), "seconds": round(time.time() - start, 1)})
        print(f"  [{i}/{len(combos)}] {params} -> val_rmse={result.best_val_rmse:.4f}", flush=True)
        if best is None or result.best_val_rmse < best[1].best_val_rmse:
            best = (params, result)
    table = pd.DataFrame(rows).sort_values("val_rmse").reset_index(drop=True)
    return table, best[0], best[1]
