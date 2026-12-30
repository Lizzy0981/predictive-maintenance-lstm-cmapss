# ──────────────────────────────────────────────────────────────────────────────
# download_data.py · Descarga el subconjunto FD001 de NASA C-MAPSS a ./data
# Fuente original: NASA Ames Prognostics Data Repository (Saxena & Goebel, 2008).
# Este script usa un espejo público en GitHub y VERIFICA la estructura esperada
# (100 motores de entrenamiento y 100 de prueba) antes de dar el resultado por bueno.
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# ──────────────────────────────────────────────────────────────────────────────
"""Descarga y valida train_FD001, test_FD001 y RUL_FD001."""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master"
FILES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> int:
    DATA_DIR.mkdir(exist_ok=True)
    for name in FILES:
        target = DATA_DIR / name
        if not target.exists():
            print(f"Descargando {name} ...")
            urllib.request.urlretrieve(f"{BASE}/{name}", target)

    train = pd.read_csv(DATA_DIR / "train_FD001.txt", sep=r"\s+", header=None)
    test = pd.read_csv(DATA_DIR / "test_FD001.txt", sep=r"\s+", header=None)
    rul = pd.read_csv(DATA_DIR / "RUL_FD001.txt", header=None)
    ok = (train.shape[1] == 26 and train[0].nunique() == 100
          and test[0].nunique() == 100 and len(rul) == 100)
    print("Estructura verificada (26 columnas, 100 motores)." if ok
          else "ERROR: la estructura no coincide con FD001.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
