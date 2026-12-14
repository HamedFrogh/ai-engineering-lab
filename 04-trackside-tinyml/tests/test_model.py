import numpy as np

from trackside.model import (
    L1,
    L2,
    TrainConfig,
    forward,
    init_params,
    loss_and_grads,
    predict,
    to_float_input,
    train,
)
from trackside.signals import AXES, CLASSES, WINDOW, make_dataset, make_stream


def test_dataset_shapes_balance_and_determinism():
    d = make_dataset(20, seed=1)
    assert d.x.shape == (80, WINDOW, AXES) and d.x.dtype == np.int16
    assert np.bincount(d.y).tolist() == [20] * len(CLASSES)
    assert np.array_equal(d.x, make_dataset(20, seed=1).x)
    assert not np.array_equal(d.x, make_dataset(20, seed=2).x)


def test_stream_has_labelled_events():
    stream, events = make_stream(90, seed=3)
    assert stream.shape == (90 * 128, AXES)
    assert events and all(0 <= e.start_s < e.end_s <= 90 for e in events)


def test_architecture_dimensions():
    p = init_params(0)
    logits, t = forward(p, np.zeros((2, WINDOW, AXES)), keep=True)
    assert t["a1"].shape == (2, L1, 8) and t["a2"].shape == (2, L2, 16)
    assert logits.shape == (2, len(CLASSES))
    assert p.count() == 852


def test_gradients_match_finite_differences():
    d = make_dataset(4, seed=5)
    x, y = to_float_input(d.x), d.y
    p = init_params(3)
    _, grads = loss_and_grads(p, x, y, 0.0)
    rng = np.random.default_rng(0)
    for name in ("w1", "b1", "w2", "b2", "w3", "b3"):
        arr = getattr(p, name)
        for _ in range(3):
            i = tuple(rng.integers(0, s) for s in arr.shape)
            eps = 1e-6
            arr[i] += eps
            up, _ = loss_and_grads(p, x, y, 0.0)
            arr[i] -= 2 * eps
            down, _ = loss_and_grads(p, x, y, 0.0)
            arr[i] += eps
            assert np.isclose((up - down) / (2 * eps), grads[name][i], rtol=1e-2, atol=1e-6)


def test_short_training_learns_the_classes():
    tr, va = make_dataset(300, seed=10), make_dataset(60, seed=11)
    p, hist = train(to_float_input(tr.x), tr.y, to_float_input(va.x), va.y, TrainConfig(epochs=8, batch_size=32))
    assert max(hist.val_acc) > 0.8
    assert (predict(p, to_float_input(va.x)) == va.y).mean() == max(hist.val_acc)
