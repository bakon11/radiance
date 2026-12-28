/* rad_metal.h -- Metal dispatch bridge for device kernel plugins on Apple hosts.
 *
 * A Metal kernel needs the core's MTLCommandQueue and the MTLBuffer backing an operand's device
 * allocation; both are opaque here. A plugin compiled as Objective-C++ casts the handles back to
 * Metal's types. Present only in a build with the Metal backend (RAD_WITH_METAL=ON). */
#ifndef RAD_METAL_H
#define RAD_METAL_H

#include "rad_types.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The system Metal device (id<MTLDevice>), or NULL when there is none. */
void* rad_metal_device(void);
/* The command queue (id<MTLCommandQueue>) a stream submits to, or NULL. */
void* rad_metal_queue(RadStream stream);
/* The MTLBuffer and byte offset covering [p, p + bytes) in a device allocation; 1 when found. */
int   rad_metal_span(const void* p, int64_t bytes, void** buffer, int64_t* offset);
/* The stream's open compute encoder (id<MTLComputeCommandEncoder>); the backend opens a command
 * buffer and encoder on first use and commits it at sync and event points. NULL on failure. */
void* rad_metal_encoder(RadStream stream);
/* End any open compute encoder and commit the stream's command buffer; it stays in flight. */
int   rad_metal_flush(RadStream stream);
/* First-GPU-use a 4-byte read of every registered MTLBuffer of at least 16 MiB. A shared
 * MTLBuffer's first use in a process pays its driver mapping setup on the host (measured
 * ~10 ms/GiB; 128 GiB = 1.24 s), before any kernel runs. Called once after load so the first
 * prefill does not pay the weights pool's share. */
void  rad_metal_prefault_all(void);
/* Append one kernel dispatch to the stream's open encoder: `n_buffers` MTLBuffers at `offsets`,
 * the argument struct at slot n_buffers. `threadgroups` selects dispatchThreadgroups over
 * dispatchThreads. RAD_OK or an error. */
int   rad_metal_dispatch(RadStream stream, void* pipeline, void* const* buffers,
                         const int64_t* offsets, int n_buffers, const void* args, size_t args_size,
                         uint32_t grid_x, uint32_t grid_y, uint32_t threadgroup, int threadgroups);
/* Dispatches appended through rad_metal_dispatch since process start: the host launch counter the
 * decode launch probe reads (deltas around a pass give its launch count). */
uint64_t rad_metal_launches(void);
/* Backend submission counters since process start (slice 162 launch-gap map; slice 163 adds
 * barriers): command buffers, commits, encoders, event records/waits, command-buffer waits,
 * gates, and memoryBarriers emitted in the concurrent encoder. Deltas around a pass. */
typedef struct RadMetalStats {
    uint64_t command_buffers;   /* command buffers opened */
    uint64_t commits;           /* command buffer commits */
    uint64_t compute_encoders;  /* compute encoders created */
    uint64_t blit_encoders;     /* blit encoders created */
    uint64_t event_records;     /* rad_event_record calls (each ends the encoder) */
    uint64_t event_waits;       /* rad_event_wait calls (stream-side waits) */
    uint64_t cb_waits;          /* waitUntilCompleted calls */
    uint64_t gates;             /* rad_stream_gate calls */
    uint64_t barriers;          /* memoryBarrierWithScope in the concurrent encoder */
} RadMetalStats;
void rad_metal_stats(RadMetalStats* out);
/* Extra read/write byte range of the current op (plugin per-stream scratch that is not an
 * operand or op scratch): the live hazard schedule orders other ops against it. No-op when the
 * concurrent schedule is off. */
void rad_metal_op_range(RadStream stream, const void* p, int64_t bytes, int wr);
/* Register a callback the backend invokes for every stream it destroys, after the stream's work
 * is synced, so a kernel plugin can release per-stream Metal buffers keyed by RadStream.
 * Callbacks are process-wide and called in registration order. */
void rad_metal_on_stream_destroy(void (*fn)(RadStream stream));

#ifdef __cplusplus
}
#endif

#endif /* RAD_METAL_H */
