"""Compile the C engine with the host compiler and run it on windows, for parity checks."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .signals import CLASSES

CFLAGS = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Werror"]
ENGINE = ["trackside.c", "host_main.c"]


def compiler() -> str | None:
    return os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def build(src_dir: Path, model_dir: Path, out: Path) -> Path:
    cc = compiler()
    if cc is None:
        raise RuntimeError("no C compiler found (set CC)")
    if (src_dir / "model_data.h").exists():
        # A quoted include finds a header next to trackside.c before any -I path, which would mix
        # one model's constants with another model's arrays.
        raise RuntimeError(f"{src_dir} must not contain model_data.h; generated files go in a model directory")
    sources = [str(src_dir / f) for f in ENGINE] + [str(model_dir / "model_data.c")]
    cmd = [cc, *CFLAGS, f"-I{model_dir}", f"-I{src_dir}", *sources, "-o", str(out)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


def run(binary: Path, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (predicted classes, int8 logits) from the compiled engine."""
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "windows.bin"
        np.ascontiguousarray(windows, dtype="<i2").tofile(data)
        res = subprocess.run([str(binary), str(data)], check=True, capture_output=True, text=True)
    rows = np.array([[int(v) for v in line.split()] for line in res.stdout.splitlines()], dtype=np.int64)
    if rows.shape != (len(windows), 1 + len(CLASSES)):
        raise RuntimeError(f"unexpected engine output shape {rows.shape}")
    return rows[:, 0], rows[:, 1:]


def arena_bytes(binary: Path) -> int:
    res = subprocess.run([str(binary), "--info"], check=True, capture_output=True, text=True)
    return int(res.stdout.split()[1])
