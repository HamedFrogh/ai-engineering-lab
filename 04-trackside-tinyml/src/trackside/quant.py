"""Post-training int8 quantization and the integer reference model.

Scheme (the one TFLite Micro and CMSIS-NN use, with zero points fixed at 0):

- Weights: int8, symmetric, one scale per output channel.
- Activations: int8, symmetric, one scale per tensor, calibrated on held-out windows.
- Biases: int32 at scale ``input_scale * weight_scale``.
- Rescaling between layers: a 32-bit fixed-point multiplier and a shift, so the device never touches
  a float.
- Input: raw int16 sensor counts. The per-axis mean is removed in integer arithmetic and the result is
  requantized to int8, so even pre-processing is float-free.

``QuantModel.run`` is the bit-exact reference for the C engine in ``c/trackside.c``: the parity test
compiles the C code and checks that every logit matches on every test window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fixedpoint import multiplier_value, quantize_multiplier, requantize
from .model import KERNEL, Params, _windows, center_counts, forward, to_float_input
from .signals import COUNTS_PER_G


@dataclass
class QLayer:
    w: np.ndarray  # int8 weights, conv: (Cout, K, Cin), dense: (Cout, Cin)
    b: np.ndarray  # int32 bias (Cout,)
    mult: np.ndarray  # int32 multipliers (Cout,)
    shift: np.ndarray  # int8 shifts (Cout,)
    relu: bool


@dataclass
class QuantModel:
    in_mult: int
    in_shift: int
    in_scale: float
    act_scales: dict[str, float]
    conv1: QLayer
    conv2: QLayer
    dense: QLayer

    # --- integer inference ---------------------------------------------------------------------
    def prepare(self, x_counts: np.ndarray) -> np.ndarray:
        """Raw int16 counts (N, T, A) -> int8 model input, integer-only."""
        return np.clip(requantize(center_counts(x_counts), self.in_mult, self.in_shift), -128, 127)

    @staticmethod
    def _requant_channels(acc: np.ndarray, layer: QLayer) -> np.ndarray:
        out = np.empty_like(acc)
        for c in range(acc.shape[-1]):
            out[..., c] = requantize(acc[..., c], int(layer.mult[c]), int(layer.shift[c]))
        lo = 0 if layer.relu else -128
        return np.clip(out, lo, 127)

    def _conv(self, x: np.ndarray, layer: QLayer) -> np.ndarray:
        idx = _windows(x.shape[1])
        cols = x[:, idx, :].reshape(x.shape[0], idx.shape[0], -1).astype(np.int64)
        acc = cols @ layer.w.reshape(layer.w.shape[0], -1).T.astype(np.int64) + layer.b.astype(np.int64)
        return self._requant_channels(acc, layer)

    def logits_int8(self, x_counts: np.ndarray) -> np.ndarray:
        x = self.prepare(x_counts)
        a1 = self._conv(x, self.conv1)
        a2 = self._conv(a1, self.conv2)
        n = a2.shape[1]
        pooled = (a2.sum(axis=1) + n // 2) // n  # values are >= 0 after ReLU
        acc = pooled @ self.dense.w.T.astype(np.int64) + self.dense.b.astype(np.int64)
        return self._requant_channels(acc, self.dense)

    def predict(self, x_counts: np.ndarray) -> np.ndarray:
        return self.logits_int8(x_counts).argmax(axis=1)

    # --- size accounting -----------------------------------------------------------------------
    def flash_bytes(self) -> int:
        """Bytes of constant model data: int8 weights, int32 biases and multipliers, int8 shifts."""
        total = 0
        for layer in (self.conv1, self.conv2, self.dense):
            total += layer.w.size + 4 * layer.b.size + 4 * layer.mult.size + layer.shift.size
        return total + 4 + 1  # input multiplier + shift


def macs() -> int:
    from .model import C1, C2, L1, L2
    from .signals import AXES, CLASSES

    return L1 * C1 * KERNEL * AXES + L2 * C2 * KERNEL * C1 + C2 * len(CLASSES)


def arena_bytes() -> int:
    """Peak activation RAM with two ping-pong buffers, as the C engine allocates it."""
    from .model import C1, C2, L1, L2
    from .signals import AXES, WINDOW

    sizes = [WINDOW * AXES, L1 * C1, L2 * C2]
    return max(sizes[0] + sizes[1], sizes[1] + sizes[2])


def dead_filters(w: np.ndarray, ratio: float = 1e-3) -> int:
    """Filters whose weights collapsed to ~0 in training: free to prune."""
    peak = np.abs(w.reshape(w.shape[0], -1)).max(axis=1)
    return int((peak < ratio * peak.max()).sum())


def _quantize_layer(w: np.ndarray, b: np.ndarray, s_in: float, s_out: float, relu: bool) -> QLayer:
    flat = w.reshape(w.shape[0], -1)
    peak = np.abs(flat).max(axis=1)
    # Filters that died during training have near-zero weights; give them a sane scale so their bias
    # still fits in int32 (their weights quantize to 0, which is what they effectively are).
    s_w = np.maximum(peak, 1e-3 * peak.max()) / 127.0
    wq = np.clip(np.round(flat / s_w[:, None]), -127, 127).astype(np.int8).reshape(w.shape)
    bq = np.round(b / (s_in * s_w)).astype(np.int64)
    if np.any(np.abs(bq) > 2**31 - 1):
        raise ValueError("bias overflows int32")
    mults, shifts = zip(*(quantize_multiplier(s_in * sw / s_out) for sw in s_w), strict=True)
    return QLayer(
        w=wq,
        b=bq.astype(np.int32),
        mult=np.array(mults, dtype=np.int64).astype(np.int32),
        shift=np.array(shifts, dtype=np.int8),
        relu=relu,
    )


def quantize(p: Params, calib_counts: np.ndarray, percentile: float = 99.99) -> QuantModel:
    """Calibrate activation ranges on representative windows and convert to int8."""
    x = to_float_input(calib_counts)
    _, t = forward(p, x, keep=True)
    logits = forward(p, x)

    in_range = float(np.percentile(np.abs(x), percentile))
    in_mult, in_shift = quantize_multiplier(127.0 / (in_range * COUNTS_PER_G))
    # The scale the device actually applies (after rounding the multiplier), so later layers agree.
    in_scale = 1.0 / (COUNTS_PER_G * multiplier_value(in_mult, in_shift))

    s1 = float(np.percentile(t["a1"], percentile)) / 127.0
    s2 = float(np.percentile(t["a2"], percentile)) / 127.0
    s3 = float(np.abs(logits).max()) / 127.0
    return QuantModel(
        in_mult=in_mult,
        in_shift=in_shift,
        in_scale=in_scale,
        act_scales={"conv1": s1, "conv2": s2, "logits": s3},
        conv1=_quantize_layer(p.w1, p.b1, in_scale, s1, relu=True),
        conv2=_quantize_layer(p.w2, p.b2, s1, s2, relu=True),
        # Average pooling keeps the conv2 scale.
        dense=_quantize_layer(p.w3, p.b3, s2, s3, relu=False),
    )


def save(q: QuantModel, path) -> None:
    arrays = {"in": np.array([q.in_mult, q.in_shift], dtype=np.int64), "in_scale": np.array(q.in_scale)}
    arrays["act_scales"] = np.array([q.act_scales[k] for k in ("conv1", "conv2", "logits")])
    for name in ("conv1", "conv2", "dense"):
        layer: QLayer = getattr(q, name)
        for field in ("w", "b", "mult", "shift"):
            arrays[f"{name}_{field}"] = getattr(layer, field)
    np.savez(path, **arrays)


def load(path) -> QuantModel:
    d = np.load(path)

    def layer(name: str, relu: bool) -> QLayer:
        return QLayer(d[f"{name}_w"], d[f"{name}_b"], d[f"{name}_mult"], d[f"{name}_shift"], relu)

    s = d["act_scales"]
    return QuantModel(
        in_mult=int(d["in"][0]),
        in_shift=int(d["in"][1]),
        in_scale=float(d["in_scale"]),
        act_scales={"conv1": float(s[0]), "conv2": float(s[1]), "logits": float(s[2])},
        conv1=layer("conv1", True),
        conv2=layer("conv2", True),
        dense=layer("dense", False),
    )


__all__ = ["QLayer", "QuantModel", "arena_bytes", "dead_filters", "load", "macs", "quantize", "save"]
