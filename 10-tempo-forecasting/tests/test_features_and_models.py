import numpy as np

from tempo import features as F
from tempo import models as M


def test_features_never_see_the_future(small_panel):
    p = small_panel
    d = 200
    X1, _, _ = F.rows(p, [d])
    p.y[:, d + 1 :] += 1000  # change everything after the origin
    try:
        X2, _, _ = F.rows(p, [d])
    finally:
        p.y[:, d + 1 :] -= 1000
    assert np.allclose(X1, X2)


def test_seasonal_naive_repeats_last_week():
    y = np.arange(30, dtype=float)[None, :]
    f = M.seasonal_naive(y, d=20, horizon=14)
    assert list(f[0, :7]) == [14, 15, 16, 17, 18, 19, 20]
    assert list(f[0, 7:]) == [14, 15, 16, 17, 18, 19, 20]


def test_quantile_interpolation():
    preds = np.array([[0, 1, 2, 3, 4, 5, 6.0]])
    assert M.quantile_at(M.QUANTILES, preds, np.array([0.5]))[0] == 3.0
    assert 3.0 < M.quantile_at(M.QUANTILES, preds, np.array([0.6]))[0] < 4.0


def test_global_model_quantiles_are_ordered_and_non_negative(small_forecaster):
    out = small_forecaster.forecast(0, 28)
    q = out["quantiles"]
    assert (q >= 0).all()
    assert (np.diff(q, axis=1) >= 0).all()
    assert (out["lo"] <= out["median"] + 1e-9).all() and (out["median"] <= out["hi"] + 1e-9).all()
