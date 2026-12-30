# ──────────────────────────────────────────────────────────────────────────────
# pipeline.py · Flujo completo: datos -> Grid Search -> prueba -> XAI -> resultados
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# Uso:  python -m predictive_maintenance.pipeline --data-dir data --out results
# ──────────────────────────────────────────────────────────────────────────────
"""Orquesta el proyecto y guarda métricas y gráficas en `results/`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from . import data as D
from .evaluate import extrinsic_metrics, intrinsic_metrics
from .explain import sensor_importance
from .train import predict, set_seed
from .tune import DEFAULT_GRID, grid_search

WINDOW = 30
SEED = 42
QUICK_GRID = {"hidden_size": [32], "num_layers": [1], "lr": [3e-3]}


def run(data_dir: Path, out_dir: Path, quick: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    set_seed(SEED)

    # 1) Datos: RUL, sensores útiles y escalado ajustado solo con entrenamiento.
    train = D.add_rul(D.load_split(data_dir / "train_FD001.txt"))
    test = D.load_split(data_dir / "test_FD001.txt")
    rul_true = pd.read_csv(data_dir / "RUL_FD001.txt", header=None)[0].to_numpy(dtype=np.float32)
    features = D.select_sensors(train)
    scaler = D.MinMaxScaler().fit(train, features)
    train_s, test_s = scaler.transform(train), scaler.transform(test)

    # 2) Separación por motores y ventanas deslizantes.
    tr_units, val_units = D.split_units(train_s["unit"].to_numpy(), seed=SEED)
    x_tr, y_tr = D.make_windows(train_s[train_s.unit.isin(tr_units)], features, WINDOW)
    x_val, y_val = D.make_windows(train_s[train_s.unit.isin(val_units)], features, WINDOW)
    cap = float(D.RUL_CAP)
    print(f"Sensores usados: {len(features)} | ventanas train={len(x_tr)} val={len(x_val)}")

    # 3) Grid Search sobre la LSTM (RUL normalizada por el tope).
    grid = QUICK_GRID if quick else DEFAULT_GRID
    table, best_params, best = grid_search(
        x_tr, y_tr / cap, x_val, y_val / cap, grid,
        epochs=3 if quick else 15,
    )
    table.to_csv(out_dir / "grid_search.csv", index=False)

    # 4) Evaluación en prueba: la última ventana de cada motor frente a la RUL real.
    x_test = D.last_windows(test_s, features, WINDOW)
    lstm_pred = predict(best.model, x_test) * cap
    y_test = np.minimum(rul_true, cap)  # Misma convención de tope que en entrenamiento.

    # Línea base: gradiente boosting sobre la ventana aplanada.
    baseline = HistGradientBoostingRegressor(random_state=SEED)
    baseline.fit(x_tr.reshape(len(x_tr), -1), y_tr)
    base_pred = np.clip(baseline.predict(x_test.reshape(len(x_test), -1)), 0, cap)

    metrics = {
        "best_params": best_params,
        "lstm": {"intrinsic": intrinsic_metrics(y_test, lstm_pred),
                 "extrinsic": extrinsic_metrics(y_test, lstm_pred)},
        "baseline_hist_gradient_boosting": {
            "intrinsic": intrinsic_metrics(y_test, base_pred),
            "extrinsic": extrinsic_metrics(y_test, base_pred)},
        "setup": {"window": WINDOW, "rul_cap": D.RUL_CAP, "seed": SEED,
                  "n_features": len(features), "n_test_engines": int(len(y_test)),
                  "quick_mode": quick},
    }

    # 5) Explicabilidad con SHAP.
    rng = np.random.default_rng(SEED)
    bg = x_tr[rng.choice(len(x_tr), 100, replace=False)]
    smp = x_test[: (10 if quick else 50)]
    imp = sensor_importance(best.model, bg, smp, features)
    imp.to_csv(out_dir / "sensor_importance.csv", index=False)

    # 6) Gráficas.
    _plot_predictions(y_test, lstm_pred, out_dir / "rul_prediccion.png")
    _plot_importance(imp, out_dir / "shap_sensores.png")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def _plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    order = np.argsort(y_true)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(y_true[order], label="RUL real", color="#1F3864", lw=2)
    ax.plot(y_pred[order], label="RUL predicha (LSTM)", color="#E4572E", lw=1.6)
    ax.set(xlabel="Motores de prueba (ordenados por RUL real)", ylabel="Ciclos restantes",
           title="Predicción de vida útil restante: motores de prueba FD001")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_importance(imp: pd.DataFrame, path: Path) -> None:
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top["sensor"], top["mean_abs_shap"], color="#2A9D8F")
    ax.set(xlabel="Importancia media |SHAP| (RUL normalizada)", title="Sensores que más influyen en la predicción")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--quick", action="store_true", help="Ejecución rápida de verificación.")
    a = p.parse_args()
    m = run(a.data_dir, a.out, a.quick)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
