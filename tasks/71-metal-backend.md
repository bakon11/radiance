# 71 — Metal DeviceBackend and select_backend() probe

**Status:** done
**Size:** M
**Base:** mac/metal

## Why

`core/device/dispatch.cpp` exports the `DeviceBackend` vtables and `select_backend()` today picks
AQL → host-beside-HIP → host. A Metal backend is the one piece every Mac path needs: nothing in
the interface is ROCm-shaped (see `core/device/host.cpp` g_host for the null-tape pattern).

## What

1. `core/device/metal.cpp` + header: `DeviceBackend` over Metal (MTLDevice, command queue,
   shared buffers). `unified = 1`; vram ledger = RAM. Implement count/set/props/alloc/free/
   stream/event/memcpy/memset/vmem/vram_used/stream_gate; null tapes/DMA/PCI/expert-prefetch.
2. Export `metal_backend()` like `host_backend()`; probe in `select_backend()` ahead of host
   only when built with `RAD_WITH_METAL`.
3. CMake: `RAD_WITH_METAL` option (APPLE only), link Metal + Foundation, build `rad_core` with it.
4. `rad_device_info`-style probe or a small `rad_kbench` call shows the chosen backend is metal.

## Acceptance

- Gate `radiance-mac` (Linux host-only + Mac build + `radiance --help`).
- On the Mac a probe prints backend = metal (device name, unified=1, vram = RAM).
- Without `RAD_WITH_METAL` the build and `select_backend()` are unchanged.

## Files

- `core/device/metal.cpp`
- `core/device/metal.h`
- `core/device/dispatch.cpp`
- `CMakeLists.txt`

## Done (2026-12-18)

- Gate `radiance-mac` PASS, digest `26a473d44b3aa277` (build-host 177/177 tests, build-mac
  `make -j8`, smoke-mac `radiance-on-mac-ok`).
- Mac probe `rad-device` printed `backend=metal devices=1 device="Apple M5 Ultra" arch=metal
  unified=1 ... vram_bytes=549755813888` (= `hw.memsize`) and `round-trip=ok`.
- Also added: `core/device/metal.cpp` compiled as Objective-C++ only on APPLE with the APPLE-only
  `RAD_WITH_METAL` option (default OFF); `scripts/mac/mac-build.sh` passes `-DRAD_WITH_METAL=ON`
  so the Mac gate builds Metal while plain host-only builds and `select_backend()` stay unchanged;
  `tools/rad_device.cpp` (`rad-device`) is the probe/smoke (also builds on Linux as host check).
