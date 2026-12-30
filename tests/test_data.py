# ──────────────────────────────────────────────────────────────────────────────
# test_data.py · Pruebas de preparación de datos
# Autora: Elizabeth Díaz Familia · Licencia: MIT
# ──────────────────────────────────────────────────────────────────────────────
import numpy as np

from predictive_maintenance import data as D


def test_rul_counts_down_and_is_capped(fake_df):
    out = D.add_rul(fake_df, cap=30)
    last = out[out.unit == 1].sort_values("cycle")
    assert last["rul"].iloc[-1] == 0          # El último ciclo es el fallo.
    assert out[out.unit == 3]["rul"].max() == 30  # Se respeta el tope.


def test_constant_sensor_is_dropped(fake_df):
    sensors = D.select_sensors(fake_df)
    assert "s1" not in sensors and "s2" in sensors


def test_scaler_uses_train_statistics_only(fake_df):
    feats = ["s2", "s3"]
    scaler = D.MinMaxScaler().fit(fake_df, feats)
    scaled = scaler.transform(fake_df)
    assert scaled[feats].min().min() >= 0 and scaled[feats].max().max() <= 1


def test_windows_shape_and_padding(fake_df):
    df = D.add_rul(fake_df)
    x, y = D.make_windows(df, ["s2", "s3"], window=30)
    assert x.shape == (20 + 35 + 50, 30, 2) and y.shape == (105,)
    # El primer ciclo de un motor se rellena repitiendo su primera fila.
    assert np.allclose(x[0][0], x[0][-1])


def test_last_windows_one_per_unit(fake_df):
    assert D.last_windows(fake_df, ["s2"], window=10).shape == (3, 10, 1)


def test_split_is_by_unit_without_overlap():
    units = np.repeat(np.arange(1, 11), 5)
    train, val = D.split_units(units, val_fraction=0.2, seed=1)
    assert set(train).isdisjoint(val) and len(val) == 2 and len(train) == 8
