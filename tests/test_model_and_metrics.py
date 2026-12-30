# ──────────────────────────────────────────────────────────────────────────────
# test_model_and_metrics.py · Pruebas del modelo, el entrenamiento y las métricas
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# ──────────────────────────────────────────────────────────────────────────────
import numpy as np
import torch

from predictive_maintenance.evaluate import extrinsic_metrics, intrinsic_metrics, nasa_score
from predictive_maintenance.model import LSTMRegressor
from predictive_maintenance.train import fit, predict


def test_forward_shape():
    out = LSTMRegressor(n_features=4, hidden_size=8, num_layers=2)(torch.zeros(5, 30, 4))
    assert out.shape == (5,)


def test_training_learns_a_simple_signal():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(400, 10, 3)).astype(np.float32)
    y = x[:, -1, 0].astype(np.float32)           # El objetivo es el último valor del sensor 0.
    res = fit(x[:300], y[:300], x[300:], y[300:], hidden_size=16, epochs=25, lr=1e-2, seed=0)
    baseline = float(np.sqrt(np.mean((y[300:] - y[300:].mean()) ** 2)))
    assert res.best_val_rmse < baseline          # Aprende mejor que predecir la media.


def test_training_is_reproducible():
    rng = np.random.default_rng(1)
    x = rng.uniform(size=(120, 8, 2)).astype(np.float32)
    y = x[:, -1, 1].astype(np.float32)
    a = fit(x[:90], y[:90], x[90:], y[90:], hidden_size=8, epochs=3, seed=7)
    b = fit(x[:90], y[:90], x[90:], y[90:], hidden_size=8, epochs=3, seed=7)
    assert np.allclose(predict(a.model, x[90:]), predict(b.model, x[90:]))


def test_intrinsic_metrics_known_values():
    m = intrinsic_metrics(np.array([10.0, 20.0]), np.array([12.0, 18.0]))
    assert m["rmse"] == 2.0 and m["mae"] == 2.0


def test_nasa_score_penalizes_late_more_than_early():
    true = np.array([50.0])
    assert nasa_score(true, true + 10) > nasa_score(true, true - 10)


def test_extrinsic_alerts():
    m = extrinsic_metrics(np.array([10, 20, 100, 90]), np.array([15, 40, 100, 20]), threshold=30)
    # Reales en riesgo: motores 1 y 2. Alertas emitidas: motores 1 y 4.
    # Acierto: 1 | falsa alarma: 1 | omitido: 1  ->  precisión 0.5, exhaustividad 0.5.
    assert m["precision"] == 0.5 and m["recall"] == 0.5
