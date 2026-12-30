# ──────────────────────────────────────────────────────────────────────────────
# conftest.py · Datos sintéticos pequeños para probar sin descargar C-MAPSS
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# ──────────────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import pytest

from predictive_maintenance.data import COLUMNS


@pytest.fixture
def fake_df() -> pd.DataFrame:
    """3 motores con 20, 35 y 50 ciclos; s1 es constante y el resto varía."""
    rng = np.random.default_rng(0)
    rows = []
    for unit, n in enumerate([20, 35, 50], start=1):
        for cycle in range(1, n + 1):
            vals = rng.normal(size=len(COLUMNS) - 2)
            row = dict(zip(COLUMNS, [unit, cycle, *vals]))
            row["s1"] = 5.0
            rows.append(row)
    return pd.DataFrame(rows)
