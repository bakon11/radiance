# 70 — Mac host-only build (Apple clang, arm64)

**Status:** done
**Size:** S
**Base:** mac/metal

## Why

Radiance has never been compiled on Apple silicon. The host-only CMake config passes on the Mac
Studio (cmake 3.31.8 under `~/ai/tools/cmake/CMake.app/Contents/bin`, `-DRAD_WITH_HIP=OFF
-DRAD_WITH_FFMPEG=OFF`); `make -j8` fails in four TUs. The `json.h` ctor clash and the `MODULE`
plugin link (`-undefined dynamic_lookup`) are already fixed on `mac/metal`.

## What

1. `core/runtime/cputail.cpp`: x86-only includes (`cpuid.h`, `immintrin.h`, `x86intrin.h`,
   `linux/futex.h`, `sys/syscall.h`), `__get_cpuid*`, `__builtin_cpu_supports`, the AVX-512/AVX2
   VNNI kernels, `_mm_pause`/`_mm_sfence`, `SYS_futex`, `CPU_SET`/`sched_setaffinity`.
   On `__aarch64__`: guard the x86 block; `ct_isa()` returns 0 (the tail is HIP-only anyway,
   `ct_open` returns early without `RAD_HAVE_HIP`); pause → `yield`; futex via `__ulock_wait`
   or a 1 ms poll; affinity under `__linux__`.
2. `core/runtime/xprefetch.cpp`: same x86 include block + mwaitx; on non-x86
   `xp_have_mwaitx()` = false, pause → `yield`.
3. `core/util/rowpool.cpp:95`: `pthread_setname_np` takes one argument (the name) on APPLE.
4. `core/server/documents.cpp:368`: macOS has no `sigtimedwait`; drain the pending `SIGPIPE`
   with `sigpending` + `sigwait`.
5. Gate `radiance-mac` (Linux host-only `build.sh --no-hip -b build-host` incl. fast tests;
   Mac build via `scripts/mac/mac-build.sh`; Mac smoke `radiance --help`). Quote its digest.

## Acceptance

- `harbor gate radiance-mac --repo <worktree>` passes; digest quoted.
- `scripts/mac/mac-smoke.sh` on the slice tree prints radiance-on-mac-ok.
- Diff touches only the four source files and `MEMORY.md`; Linux host tests unchanged.
- No x86_64 behaviour change: every guard is `#if defined(__x86_64__)` (or equivalent) plus a
  portable fallback.

## Files

- `core/runtime/cputail.cpp`
- `core/runtime/xprefetch.cpp`
- `core/util/rowpool.cpp`
- `core/server/documents.cpp`
- `MEMORY.md`

## Done (2026-12-19)

- Gate `radiance-mac` PASS, digest `96f3b5fc58658020` (build-host 177/177 tests, build-mac full
  `make -j8`, smoke-mac `radiance-on-mac-ok`).
- Scope grew beyond the four files: every Linux/x86-only name in `core/`, `tools/` and `tests/`
  that Apple clang/arm64 rejected was guarded (`stallwatch`, `host` mremap, `directio`, `radfile`,
  `table_copy`/`table_share`, `caps_cache`/`engine`, `engine_load`, `kld`, `rad_graph`,
  `rowprefetch`, `json.h`, test/tool helpers, Mach-O link flags). See the commit diff.
