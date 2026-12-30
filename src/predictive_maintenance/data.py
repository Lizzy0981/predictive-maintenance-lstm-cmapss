# ──────────────────────────────────────────────────────────────────────────────
# data.py · Carga, limpieza y ventanas deslizantes de C-MAPSS (subconjunto FD001)
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# ──────────────────────────────────────────────────────────────────────────────
"""Preparación de datos: RUL, selección de sensores, escalado y ventanas."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
RUL_CAP = 125  # Tope habitual de RUL: antes de ese punto el motor se considera sano.


def load_split(path: str | Path) -> pd.DataFrame:
    """Lee un archivo de texto de C-MAPSS (26 columnas separadas por espacios)."""
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def add_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Añade la columna `rul` = ciclos restantes hasta el fallo, limitada a `cap`."""
    out = df.copy()
    last_cycle = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = (last_cycle - out["cycle"]).clip(upper=cap)
    return out


def select_sensors(train: pd.DataFrame, tol: float = 1e-6) -> list[str]:
    """Devuelve los sensores con variación real (descarta los constantes)."""
    sensors = [c for c in train.columns if c.startswith("s")]
    return [c for c in sensors if train[c].std() > tol]


class MinMaxScaler:
    """Escalador min-max ajustado SOLO con datos de entrenamiento (sin fuga)."""

    def fit(self, df: pd.DataFrame, features: list[str]) -> "MinMaxScaler":
        self.features = features
        self.min_ = df[features].min()
        self.range_ = (df[features].max() - self.min_).replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.features] = (df[self.features] - self.min_) / self.range_
        return out


def _window_for_unit(values: np.ndarray, end: int, window: int) -> np.ndarray:
    """Ventana de `window` filas que termina en `end`; rellena repitiendo la primera fila."""
    start = end - window + 1
    if start >= 0:
        return values[start : end + 1]
    pad = np.repeat(values[:1], -start, axis=0)
    return np.vstack([pad, values[: end + 1]])


def make_windows(
    df: pd.DataFrame, features: list[str], window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Genera una ventana por ciclo de cada motor. Devuelve (X, y) en float32."""
    xs, ys = [], []
    for _, g in df.groupby("unit"):
        values = g[features].to_numpy(dtype=np.float32)
        ruls = g["rul"].to_numpy(dtype=np.float32)
        for end in range(len(g)):
            xs.append(_window_for_unit(values, end, window))
            ys.append(ruls[end])
    return np.stack(xs), np.asarray(ys, dtype=np.float32)


def last_windows(
    df: pd.DataFrame, features: list[str], window: int
) -> np.ndarray:
    """Una ventana por motor, la del último ciclo observado (protocolo de prueba)."""
    xs = []
    for _, g in df.groupby("unit"):
        values = g[features].to_numpy(dtype=np.float32)
        xs.append(_window_for_unit(values, len(g) - 1, window))
    return np.stack(xs)


def split_units(
    units: np.ndarray, val_fraction: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Separa MOTORES (no filas) en entrenamiento/validación para evitar fuga temporal."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(np.unique(units))
    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    return shuffled[n_val:], shuffled[:n_val]
