#pragma once
#include <android/hardware_buffer.h>
#include <cstddef>
#include <cstdint>
struct ANativeWindow; struct ASurfaceControl; struct ASurfaceTransaction; struct ASurfaceTransactionStats;
struct ARect { int32_t left, top, right, bottom; };
enum { ASURFACE_TRANSACTION_VISIBILITY_SHOW = 1, ASURFACE_TRANSACTION_TRANSPARENCY_OPAQUE = 2 };
typedef void (*ASurfaceTransaction_OnComplete)(void *, ASurfaceTransactionStats *);
ASurfaceControl *ASurfaceControl_createFromWindow(ANativeWindow *, const char *);
void ASurfaceControl_release(ASurfaceControl *);
ASurfaceTransaction *ASurfaceTransaction_create();
void ASurfaceTransaction_delete(ASurfaceTransaction *);
void ASurfaceTransaction_apply(ASurfaceTransaction *);
void ASurfaceTransaction_reparent(ASurfaceTransaction *, ASurfaceControl *, ASurfaceControl *);
inline void ASurfaceTransaction_setVisibility(ASurfaceTransaction *, ASurfaceControl *, int) {}
inline void ASurfaceTransaction_setZOrder(ASurfaceTransaction *, ASurfaceControl *, int32_t) {}
inline void ASurfaceTransaction_setBufferTransparency(ASurfaceTransaction *, ASurfaceControl *, int) {}
inline void ASurfaceTransaction_setGeometry(ASurfaceTransaction *, ASurfaceControl *, const ARect &, const ARect &, int32_t) {}
void ASurfaceTransaction_setBuffer(ASurfaceTransaction *, ASurfaceControl *, AHardwareBuffer *, int fd);
void ASurfaceTransaction_setOnComplete(ASurfaceTransaction *, void *, ASurfaceTransaction_OnComplete);
void ASurfaceTransactionStats_getASurfaceControls(ASurfaceTransactionStats *, ASurfaceControl ***, size_t *);
void ASurfaceTransactionStats_releaseASurfaceControls(ASurfaceControl **);
int ASurfaceTransactionStats_getPreviousReleaseFenceFd(ASurfaceTransactionStats *, ASurfaceControl *);
int ASurfaceTransactionStats_getPresentFenceFd(ASurfaceTransactionStats *);
int64_t ASurfaceTransactionStats_getLatchTime(ASurfaceTransactionStats *);
