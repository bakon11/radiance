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

#ifdef __cplusplus
}
#endif

#endif /* RAD_METAL_H */
