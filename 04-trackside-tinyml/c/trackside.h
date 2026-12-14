/*
 * Trackside: int8 vibration classifier for microcontrollers.
 *
 * Portable C99, no malloc, no floats, no libraries beyond <stdint.h>.
 * Input is one second of raw accelerometer counts (int16, +/-4 g, 128 Hz), interleaved x,y,z.
 */
#ifndef TRACKSIDE_H
#define TRACKSIDE_H

#include <stdint.h>

#include "model_data.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Classify one window. raw holds TRACKSIDE_WINDOW samples of TRACKSIDE_AXES axes, interleaved
 * (x0, y0, z0, x1, ...). If logits is not NULL it receives the int8 logits. Returns the class index. */
int trackside_classify(const int16_t raw[TRACKSIDE_WINDOW * TRACKSIDE_AXES], int8_t logits[TRACKSIDE_CLASSES]);

/* Human-readable class name for an index returned by trackside_classify. */
const char *trackside_class_name(int index);

/* Bytes of activation memory the engine uses (a static buffer, no heap). */
uint32_t trackside_arena_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* TRACKSIDE_H */
