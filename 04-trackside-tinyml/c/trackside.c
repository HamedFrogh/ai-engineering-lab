/*
 * Trackside int8 inference engine. Bit-exact with trackside/quant.py (QuantModel.logits_int8).
 *
 * Requantization uses the gemmlowp / TFLite Micro fixed-point primitives, so the arithmetic is the
 * same as CMSIS-NN's reference kernels: 32-bit multiplier, rounding doubling high multiply, then a
 * rounding right shift.
 */
#include "trackside.h"

#include <stddef.h>

#define L1 TRACKSIDE_OUT_LEN(TRACKSIDE_WINDOW)
#define L2 TRACKSIDE_OUT_LEN(L1)

#define SIZE_IN (TRACKSIDE_WINDOW * TRACKSIDE_AXES)
#define SIZE_A1 (L1 * TRACKSIDE_C1)
#define SIZE_A2 (L2 * TRACKSIDE_C2)
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
#define ARENA_BYTES MAX2(SIZE_IN + SIZE_A1, SIZE_A1 + SIZE_A2)

/* One static buffer: [input .. a1] during conv1, then [a2 .. a1] during conv2. */
static int8_t arena[ARENA_BYTES];

static int32_t srdhm(int32_t a, int32_t b) {
    if (a == b && a == INT32_MIN) {
        return INT32_MAX;
    }
    int64_t ab = (int64_t)a * (int64_t)b;
    int64_t nudge = ab >= 0 ? (1LL << 30) : (1 - (1LL << 30));
    return (int32_t)((ab + nudge) / (1LL << 31));
}

static int32_t rounding_divide_by_pot(int32_t x, int exponent) {
    if (exponent == 0) {
        return x;
    }
    int32_t mask = (int32_t)((1LL << exponent) - 1);
    int32_t remainder = x & mask;
    int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

static int32_t requantize(int32_t acc, int32_t mult, int shift) {
    int left = shift > 0 ? shift : 0;
    int right = shift > 0 ? 0 : -shift;
    return rounding_divide_by_pot(srdhm(acc * (1 << left), mult), right);
}

static int32_t clamp(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : (v > hi ? hi : v); }

static int32_t rounded_div(int32_t x, int32_t n) {
    return x >= 0 ? (x + n / 2) / n : -((-x + n / 2) / n);
}

/* Remove each axis' window mean (gravity, bias) and requantize counts to int8. */
static void prepare(const int16_t *raw, int8_t *out) {
    for (int a = 0; a < TRACKSIDE_AXES; a++) {
        int32_t sum = 0;
        for (int t = 0; t < TRACKSIDE_WINDOW; t++) {
            sum += raw[t * TRACKSIDE_AXES + a];
        }
        int32_t mean = rounded_div(sum, TRACKSIDE_WINDOW);
        for (int t = 0; t < TRACKSIDE_WINDOW; t++) {
            int32_t centered = (int32_t)raw[t * TRACKSIDE_AXES + a] - mean;
            int32_t q = requantize(centered, TRACKSIDE_IN_MULT, TRACKSIDE_IN_SHIFT);
            out[t * TRACKSIDE_AXES + a] = (int8_t)clamp(q, -128, 127);
        }
    }
}

/* Channels-last 1-D convolution, valid padding, fused bias + requantize + ReLU. */
static void conv1d_relu(const int8_t *in, int in_len, int cin, const int8_t *w, const int32_t *bias,
                        const int32_t *mult, const int8_t *shift, int cout, int8_t *out) {
    int out_len = TRACKSIDE_OUT_LEN(in_len);
    for (int t = 0; t < out_len; t++) {
        const int8_t *window = in + t * TRACKSIDE_STRIDE * cin;
        for (int c = 0; c < cout; c++) {
            const int8_t *wc = w + c * TRACKSIDE_KERNEL * cin;
            int32_t acc = bias[c];
            for (int i = 0; i < TRACKSIDE_KERNEL * cin; i++) {
                acc += (int32_t)window[i] * (int32_t)wc[i];
            }
            out[t * cout + c] = (int8_t)clamp(requantize(acc, mult[c], shift[c]), 0, 127);
        }
    }
}

int trackside_classify(const int16_t raw[TRACKSIDE_WINDOW * TRACKSIDE_AXES], int8_t logits[TRACKSIDE_CLASSES]) {
    /* a1 sits at the end of the arena; the input and then a2 reuse the start. */
    int8_t *in = arena;
    int8_t *a1 = arena + ARENA_BYTES - SIZE_A1;
    int8_t *a2 = arena;

    prepare(raw, in);
    conv1d_relu(in, TRACKSIDE_WINDOW, TRACKSIDE_AXES, trackside_w1, trackside_b1, trackside_m1, trackside_s1,
                TRACKSIDE_C1, a1);
    conv1d_relu(a1, L1, TRACKSIDE_C1, trackside_w2, trackside_b2, trackside_m2, trackside_s2, TRACKSIDE_C2, a2);

    /* Global average pool (values are >= 0 after ReLU), keeps the conv2 scale. */
    int32_t pooled[TRACKSIDE_C2];
    for (int c = 0; c < TRACKSIDE_C2; c++) {
        int32_t sum = 0;
        for (int t = 0; t < L2; t++) {
            sum += a2[t * TRACKSIDE_C2 + c];
        }
        pooled[c] = (sum + L2 / 2) / L2;
    }

    int best = 0;
    int8_t out[TRACKSIDE_CLASSES];
    for (int k = 0; k < TRACKSIDE_CLASSES; k++) {
        int32_t acc = trackside_b3[k];
        for (int c = 0; c < TRACKSIDE_C2; c++) {
            acc += pooled[c] * (int32_t)trackside_w3[k * TRACKSIDE_C2 + c];
        }
        out[k] = (int8_t)clamp(requantize(acc, trackside_m3[k], trackside_s3[k]), -128, 127);
        if (out[k] > out[best]) {
            best = k;
        }
    }
    if (logits != NULL) {
        for (int k = 0; k < TRACKSIDE_CLASSES; k++) {
            logits[k] = out[k];
        }
    }
    return best;
}

const char *trackside_class_name(int index) {
    if (index < 0 || index >= TRACKSIDE_CLASSES) {
        return "unknown";
    }
    return trackside_class_names[index];
}

uint32_t trackside_arena_bytes(void) { return (uint32_t)sizeof(arena); }
