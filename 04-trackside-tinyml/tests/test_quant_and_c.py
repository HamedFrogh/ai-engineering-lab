"""The shipped model: accuracy, bit-exact C parity, and that the committed C matches the weights."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from trackside import cbuild, export, pipeline, quant
from trackside.model import predict, to_float_input
from trackside.signals import COUNTS_PER_G, make_dataset

needs_cc = pytest.mark.skipif(cbuild.compiler() is None, reason="no C compiler")


@pytest.fixture(scope="module")
def shipped():
    return pipeline.load_shipped()


@pytest.fixture(scope="module")
def fresh():
    return make_dataset(150, seed=9001)  # windows the model has never seen


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    return cbuild.build(pipeline.C_DIR, pipeline.MODEL_DIR, tmp_path_factory.mktemp("c") / "trackside_host")


def test_shipped_int8_model_is_accurate(shipped, fresh):
    q, p = shipped
    float_pred = predict(p, to_float_input(fresh.x))
    int8_pred = q.predict(fresh.x)
    assert (float_pred == fresh.y).mean() >= 0.93
    assert (int8_pred == fresh.y).mean() >= 0.93
    assert (int8_pred == float_pred).mean() >= 0.97


def test_quantized_tensors_have_device_types(shipped):
    q, _ = shipped
    for layer in (q.conv1, q.conv2, q.dense):
        assert layer.w.dtype == np.int8 and layer.b.dtype == np.int32
        assert layer.mult.dtype == np.int32 and layer.shift.dtype == np.int8
        assert np.all(layer.mult >= 0)
    assert q.flash_bytes() <= pipeline.GATES["flash_bytes_max"]


def test_prepare_is_integer_and_scaled(shipped, fresh):
    q, _ = shipped
    xq = q.prepare(fresh.x)
    assert xq.min() >= -128 and xq.max() <= 127
    centered = to_float_input(fresh.x)
    assert np.max(np.abs(xq * q.in_scale - np.clip(centered, -128 * q.in_scale, 127 * q.in_scale))) <= q.in_scale


def test_committed_c_model_matches_committed_weights(shipped):
    q, _ = shipped
    h, c = export.render(q)
    assert (pipeline.MODEL_DIR / "model_data.h").read_text() == h
    assert (pipeline.MODEL_DIR / "model_data.c").read_text() == c


@needs_cc
def test_c_engine_is_bit_exact(shipped, fresh, engine):
    q, _ = shipped
    c_pred, c_logits = cbuild.run(engine, fresh.x)
    assert np.array_equal(c_logits, q.logits_int8(fresh.x))
    assert np.array_equal(c_pred, q.predict(fresh.x))


@needs_cc
def test_c_engine_is_bit_exact_on_extreme_inputs(shipped, engine):
    q, _ = shipped
    rng = np.random.default_rng(4)
    extremes = np.stack(
        [
            np.zeros((128, 3)),
            np.full((128, 3), 32767),
            np.full((128, 3), -32768),
            np.tile([[32767, -32768, 0], [-32768, 32767, 0]], (64, 1)),  # saturates the input stage
            rng.integers(-32768, 32768, size=(128, 3)),
            rng.integers(-COUNTS_PER_G // 50, COUNTS_PER_G // 50, size=(128, 3)) + COUNTS_PER_G,
        ]
    ).astype(np.int16)
    _, c_logits = cbuild.run(engine, extremes)
    assert np.array_equal(c_logits, q.logits_int8(extremes))


@needs_cc
def test_c_engine_reports_its_static_ram(engine):
    assert cbuild.arena_bytes(engine) == quant.arena_bytes() <= pipeline.GATES["ram_bytes_max"]


def test_engine_has_no_floats_or_heap():
    src = (pipeline.C_DIR / "trackside.c").read_text()
    for banned in ("float", "double", "malloc", "free(", "#include <math.h>"):
        assert banned not in src


@needs_cc
def test_compiles_with_strict_warnings_as_cxx(tmp_path):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    import subprocess

    src = tmp_path / "use.cpp"
    src.write_text('#include "trackside.h"\nint main() { return trackside_class_name(0)[0] == 0; }\n')
    subprocess.run(
        [
            cxx,
            "-Wall",
            "-Werror",
            f"-I{pipeline.C_DIR}",
            f"-I{pipeline.MODEL_DIR}",
            "-c",
            str(src),
            "-o",
            str(Path(tmp_path) / "use.o"),
        ],
        check=True,
    )
