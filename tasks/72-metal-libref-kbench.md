# 72 — rad-kbench on the Mac on the libref path

**Status:** ready
**Size:** M
**Base:** mac/metal

## Why

`rad-kbench` (tools/rad_kbench.cpp) with `--all-rows` / `--coverage` against `libref` is the
existing oracle for a ported kernel row. It has to configure, build and run on the Mac before any
Metal DS41 row lands.

## What

1. Build `rad-kbench` with `RAD_WITH_METAL`; make its row table pick the libref/host driver on a
   non-HIP, non-avx host (today libavx is x86_64 only — CMake adds it on x86_64 only).
2. Run `rad-kbench --all-rows` (and `--coverage`) on the Mac; record which rows run on libref and
   which are device-only (skipped).
3. List the device-only DS41 rows in the report: that list is the order of slices 73–75.

## Acceptance

- Gate `radiance-mac` passes.
- Mac output of `rad-kbench --all-rows --coverage` quoted in the report; the device-only row list
  is explicit.
- No change to the AMD/HIP build path.

## Files

- `tools/rad_kbench.cpp`
- `CMakeLists.txt`
- `MEMORY.md`
