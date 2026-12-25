// SPDX-License-Identifier: GPL-3.0-only
// C interface of liblsfg4.so. Loaded with dlopen so its direct libvulkan calls cannot bind to
// volk's same-named globals inside liblsfg-android.so.
#pragma once
#include <android/hardware_buffer.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Lsfg4Engine Lsfg4Engine;
// pack: resource pack bytes. outputs: outputCount (1..3) RGBA8 buffers in time order.
// Returns NULL on failure with a message in err.
Lsfg4Engine *lsfg4_create(const uint8_t *pack, size_t packSize, AHardwareBuffer *in0, AHardwareBuffer *in1,
                          AHardwareBuffer *const *outputs, uint32_t outputCount, uint32_t width,
                          uint32_t height, float flowScale, int fp16, char *err, size_t errSize);
// Interpolates between the previous input and the one in inputSlot (0/1). Submits and returns;
// 0 on success, otherwise a negative VkResult.
int lsfg4_submit(Lsfg4Engine *e, int inputSlot);
// Waits for the last submission. 0 on success, otherwise the VkResult (VK_TIMEOUT is positive).
int lsfg4_wait(Lsfg4Engine *e);
// Short description: precision, first-pass variant, memory.
const char *lsfg4_info(const Lsfg4Engine *e);
void lsfg4_destroy(Lsfg4Engine *e);
#ifdef __cplusplus
}
#endif
