# Trackside: a vibration classifier that fits in 2 KB and runs as int8 C on a microcontroller

Trackside takes a 3-axis accelerometer bolted next to a railway track and tells, every 250 ms, whether
it feels a **train**, a road **vehicle**, track **work** (hammering) or nothing. The model is trained in
Python, quantized to int8, and exported as dependency-free C that runs on a Cortex-M0+ with
**1.8 KB of flash and 960 bytes of RAM**, no floating point and no heap.

The hard part of edge ML is not training the model. It is proving that the C running on the device
does exactly what the model you evaluated does. Trackside's C engine is **bit-exact** with a Python
integer reference: every logit, on every test window, is identical, and CI fails if one differs.

## Results

From `trackside build` (also in [artifacts/report.md](artifacts/report.md)); CI rebuilds everything
from scratch and fails if a gate is missed.

| Metric | Value | Gate |
|---|---|---|
| Parameters | 852 | |
| Multiply-accumulates per inference | 26,064 | |
| Flash on Cortex-M0+ (engine code 732 B + model 1,117 B, `arm-none-eabi-size`) | 1,849 bytes | ≤ 4 KB |
| Static RAM (activation arena) | 960 bytes | ≤ 1 KB |
| Float accuracy (2,000 held-out windows) | 96.85% | ≥ 94% |
| Int8 accuracy | 96.45% (−0.4 pt) | drop ≤ 1.5 pt |
| C engine logits identical to the Python int8 reference | 2,000 / 2,000 | 100% |
| Train passages detected in 1 h of continuous recordings | 102 / 102 | ≥ 95% |
| False train alarms | 0 per hour | ≤ 6 per hour |
| Median alarm delay after a train arrives | 1.2 s | |
| Latency estimate on an RP2040 at 125 MHz | ≈ 1.7 ms (estimate, not measured) | |

Per-class int8 recall: quiet 98.8%, train 99.4%, vehicle 93.4%, work 94.2%. Most errors are faint
vehicles and single light hammer blows classified as background noise. Only 3 of 500 train windows
were missed, and the debouncer turns the rest into clean alarms.

At 1.7 ms per inference and one inference every 250 ms, the processor is busy under 1% of the time.

## Demo

```text
$ trackside demo
75 s recording, 297 windows every 250 ms, classified by the C engine (compiled for this machine)

ground truth:
     8.0 -   11.0 s  vehicle
    20.0 -   31.0 s  train
    42.0 -   46.0 s  work
    55.0 -   63.0 s  train

what the sensor saw (majority of the last 4 windows):
     0.8 -    8.5 s  quiet
     8.5 -   11.5 s  vehicle
    11.5 -   21.2 s  quiet
    21.2 -   31.8 s  train
    31.8 -   43.0 s  quiet
    43.0 -   44.8 s  work
    44.8 -   45.8 s  quiet
    45.8 -   47.0 s  work
    47.0 -   56.0 s  quiet
    56.0 -   63.8 s  train
    63.8 -   75.0 s  quiet

train alarms (3 of 4 windows to raise, 1 s of quiet to clear):
  raised   21.5 s, cleared   32.5 s
  raised   56.2 s, cleared   64.5 s
```

## How it works

```text
 int16 counts (128 Hz x 3 axes, 1 s window)
        │  remove per-axis mean (gravity, bias)   ── integer only
        │  requantize to int8                     ── fixed-point multiplier + shift
        ▼
 conv1d  k5 s2, 8 filters, ReLU    128x3  -> 62x8
 conv1d  k5 s2, 16 filters, ReLU    62x8  -> 29x16
 global average pool                 29x16 -> 16
 dense                                16  -> 4 logits  -> argmax
        │
        ▼  every 250 ms
 debouncer: raise "train" when 3 of the last 4 windows agree, clear after 1 s without one
```

**Training** (`model.py`). A 1-D CNN with hand-written forward and backward passes (im2col + matmul),
Adam and a cosine schedule, in plain NumPy. No deep-learning framework, so every number can be traced,
and a finite-difference test checks every gradient. Training takes about 10 seconds on a laptop CPU.

**Quantization** (`quant.py`). The TFLite Micro / CMSIS-NN scheme with zero points fixed at 0:

- int8 weights with one scale per output channel, int32 biases;
- int8 activations with one scale per tensor, calibrated on windows the model never trained on
  (99.99th percentile, so a single outlier doesn't waste the range);
- each layer's rescale `s_in * s_w / s_out` stored as a 32-bit multiplier and a shift, applied with
  the gemmlowp "saturating rounding doubling high multiply" and a rounding shift;
- the input stage turns raw sensor counts into int8 the same way, so the device never touches a float.

Two training-time effects show up in the numbers: two of the 16 conv2 filters died during training
(their weights decayed to zero). The quantizer detects these and gives them a safe scale so their
bias still fits in int32, and the build report counts them as free pruning candidates.

**The C engine** (`c/trackside.c`, about 140 lines). C99, `<stdint.h>` only, one static 960-byte arena
laid out so the second convolution overwrites the input instead of needing a third buffer. Weights
are `const` arrays in flash (`c/model/model_data.c`, generated). Compiled with
`-Wall -Wextra -Wconversion -Werror` on the host and with `arm-none-eabi-gcc` for Cortex-M0+ and M4
in CI, which also checks that no floating-point routine gets linked in.

**Proving the C is right** (`fixedpoint.py`, `tests/test_quant_and_c.py`). The Python integer model
uses the same primitives as the C, written to reproduce C semantics exactly (64-bit products,
division that truncates toward zero, arithmetic shifts). Tests compare each primitive with a direct
transcription of the C on random inputs, then compile the real engine and require identical logits on
fresh windows and on adversarial inputs (all zeros, rails at ±32767, alternating extremes that saturate
the input stage). A test also regenerates the C model from the committed weights and requires it to
match the committed files byte for byte.

One bug this caught while building it: a quoted `#include "model_data.h"` finds a header next to the
engine before any `-I` path, so a fresh build silently mixed the old model's input multiplier with the
new model's weights. Accuracy still looked plausible; parity dropped to 46%. Generated files now live
in `c/model/`, and the build refuses to compile if a header sits next to the engine.

**Data** (`signals.py`). Synthetic but physically motivated: trains produce bogie-paired wheel impacts
at a rate set by speed and axle spacing, with rail ringing at 28 to 45 Hz on top of broadband rumble;
road vehicles produce low-frequency rumble with a slow envelope; hammering produces a few strong
impacts with fast 42 to 60 Hz ringing. Every window gets a random sensor orientation, mounting gain,
gravity on a random axis, bias and noise, then int16 quantization at ±4 g, so the model can't learn
"axis 2 is loud".

## Run it

```bash
cd 04-trackside-tinyml
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

trackside demo           # shipped model on a simulated 75 s recording (uses the C engine if a compiler exists)
trackside info           # memory and compute budget
trackside build -v       # train, quantize, export C, check parity and events, write reports/report.md
trackside build --ship   # same, then copy a passing model into artifacts/ and c/model/
pytest                   # 29 tests, including C parity (needs cc or gcc)
```

Only NumPy is required. Everything runs offline and needs no API key.

### Using it on a board

Copy `c/trackside.c`, `c/trackside.h` and `c/model/` into your firmware. Configure the accelerometer
for ±4 g at 128 Hz (for an MPU-6050: `ACCEL_CONFIG = 0x08`, sample-rate divider for 128 Hz), keep a
ring buffer of the last 128 samples and call the classifier every 32 new samples:

```c
#include "trackside.h"

static int16_t window[TRACKSIDE_WINDOW * TRACKSIDE_AXES];  // x0, y0, z0, x1, ... (oldest first)

void on_32_new_samples(void) {
    int cls = trackside_classify(window, NULL);
    if (cls == 1 /* train */) {
        /* feed the debouncer, raise the warning */
    }
}
```

## Design choices

| Choice | Why | Trade-off |
|---|---|---|
| Raw-signal CNN, not hand-made features + MLP | No FFT or float feature code on the device; the convolutions learn the filters | A little more compute (26k MACs) than a feature MLP |
| Strided "valid" convolutions + global pooling | Shrinks the signal fast and keeps RAM under 1 KB | Ignores where in the window an impact happened, which this task doesn't need |
| Symmetric quantization (zero point 0) | Simpler, faster kernels; matches CMSIS-NN's symmetric weights | Post-ReLU activations use only half the int8 range (0 to 127) |
| Per-channel weight scales | Filters have very different ranges; one scale per filter keeps the small ones precise | One multiplier and shift per output channel (5 bytes each) |
| Percentile calibration for hidden layers, max for logits | Outliers don't squash the useful range; logits never clip in a way that flips the winner | Rare extreme activations saturate |
| Debounced events, not single windows | A warning system needs few false alarms more than instant reaction | About 1.2 s from a train's arrival to the alarm |

## Limits and next steps

- **The data is synthetic.** The generator is built from the physics of passing trains, but no real
  field recording was used. The next step is a labelled recording from a real track-side sensor and a
  re-run of the same pipeline; the gates and parity tests stay the same.
- **Not run on a physical board yet.** The engine is cross-compiled for Cortex-M0+ and M4 in CI, and
  its sizes are real, but the 1.7 ms latency is an estimate (8 cycles per multiply-accumulate at
  125 MHz), not a measurement. On a Cortex-M4 or M33, replacing the inner loop with CMSIS-NN's
  `arm_convolve_s8` would use the SIMD instructions.
- Quantization-aware training would recover the last 0.4 points lost to int8.
- The two dead conv2 filters could be pruned, cutting about 20% of the conv2 work.

## Stack

Python, NumPy (training and quantization from scratch), int8 post-training quantization,
fixed-point arithmetic, C99, `arm-none-eabi-gcc` (Cortex-M0+ and M4), pytest, ruff, GitHub Actions.
