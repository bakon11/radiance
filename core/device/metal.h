/* metal.h -- the Metal device backend (Apple). Compiled only when RAD_WITH_METAL is on. */
#pragma once

#include "device.h"

namespace rad {

const DeviceBackend* metal_backend(void);

}  // namespace rad
