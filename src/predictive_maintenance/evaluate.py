# ──────────────────────────────────────────────────────────────────────────────
# evaluate.py · Evaluación intrínseca (error de RUL) y extrínseca (alertas)
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# ──────────────────────────────────────────────────────────────────────────────
"""Métricas de regresión, puntaje NASA y desempeño como sistema de alertas."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Puntaje asimétrico de PHM08: penaliza más predecir tarde que predecir temprano."""
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def intrinsic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluación intrínseca: qué tan cerca está la RUL predicha de la real."""
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred),
            "nasa_score": nasa_score(y_true, y_pred)}


def extrinsic_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: int = 30) -> dict:
    """Evaluación extrínseca: ¿sirve para decidir a qué motor dar mantenimiento ya?

    Un motor está 'en riesgo' si le quedan `threshold` ciclos o menos.
    """
    true_alert, pred_alert = y_true <= threshold, y_pred <= threshold
    return {
        "threshold_cycles": threshold,
        "precision": float(precision_score(true_alert, pred_alert, zero_division=0)),
        "recall": float(recall_score(true_alert, pred_alert, zero_division=0)),
        "f1": float(f1_score(true_alert, pred_alert, zero_division=0)),
    }
