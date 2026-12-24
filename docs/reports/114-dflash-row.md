# 114 — Metal device rows for the coupled draft (`dflash_couple_propose`)

**Status:** draft (Mac run pending)

## What

108 refused `--draft-depth adaptive` (with `--draft-depth-load on`) at startup on Metal:
`dsp_declare refused (-18)` / `rad_arch_declare returned unsupported`. ds41's coupled walk gates
on `Builder::op_declared("dflash_couple_propose")`, which on a card counts only a
`RAD_DOMAIN_DEVICE` row; the Mac `spechub.so` was host-only (4 reference rows), so no such row
existed. `--draft-depth adaptive` also sets `draft_coupling` and (without `--draft-verify`)
`draft_verify_traversal`, so the sampler declares `mtp_trav_verify` too — the coupled path needs
device rows for all four spechub ops to be usable on Metal.

## Design

Apple's GPU has no `double` (MSL: "Metal does not support the double ... data types"), and every
coupling law in `abi/rad_spechub.h` is an FP64 softmax (`exp((double)kv - top)`) with a 53-bit
uniform (a 64-bit splitmix). A pure-MSL walk would need a soft-double `exp` bit-identical to the
host reference's libm — a large, cat-flaky piece of numerical code, and the "bit-exact" acceptance
would rest on it.

So the Metal rows (`plugin/spechub/spechub_metal.cpp`) are the reference arithmetic over the
card's own buffers: on Metal a device pointer **is** its host pointer (unified memory,
`core/device/metal.cpp`), and the client waits: the launcher calls `rad_stream_sync(stream)` (the
ABI device call) to finish the writes its operands come from, then runs the same
`rad_ref_*` function the oracle row runs. Bit-exact against the reference rows by construction
(same translation unit options, `-ffp-contract=off`); the cost is one stream sync per launch and
a CPU-side walk. `rope_table_f32` is the existing precedent for a device row that writes from its
launcher.

Wiring:

- `plugin/spechub/CMakeLists.txt`: a Metal branch (`APPLE AND RAD_WITH_METAL`, no HIP) builds
  `spechub.so` with `spechub_metal.cpp`, `RAD_SPECHUB_WITH_DEVICE=1`, `RAD_SPECHUB_METAL=1`,
  `RAD_SPECHUB_BUILD_TARGET="metal"`. So the Mac's `radiance_home/kernels/spechub.so` carries
  4 device rows + 4 host oracle rows (`rad_kernel_reference` 0/1 per row,
  `rad_plugin_reference` 0) and `spechub_wiring_test` still holds.
- `plugin/spechub/exports.cpp`: the `r4d_emit.h` include and the `rad_kernel_chain` claim are
  HIP-only (`!RAD_SPECHUB_METAL`) — these rows are host arithmetic, there is no r4d chain to
  wait on, and `r4d_emit.h` pulls `<hip/hip_runtime.h>`.
- `tests/dflash_couple_row_test.cpp` (new): `dflash_couple_propose`'s device row against its
  host oracle row, bit for bit, on ds41 shapes (steps 5, top_k 32, rank 256, anchor_stride ==
  steps): sampled rows, greedy rows, the request's own temperature in the draw's high bits with
  hp absent, a card mismatch, and a nasty shape (NaN / -inf unary, repeated and out-of-vocab ids,
  an anchor outside the vocabulary). Skips (77) where no device row is loaded or the backend is
  the host.
- `tests/CMakeLists.txt`: `ENABLE_EXPORTS ON` for `dflash_couple_row_test` and (on Apple) for the
  two suites that dlopen `spechub.so` (`rad_suite_core`, `rad_suite_gbnf`): the Metal rows call
  `rad_stream_sync`, a device-API symbol of the host binary, and a Mac `dlopen` fails on an
  unexported symbol (`mem_test` sets the same flag for the same reason).
- `docs/KERNELS.md`: the spechub row's Target cell names Apple Metal.

## Run (Mac)

- `dflash_couple_row_test`: bitdiff vs the host reference
- adaptive config: `kernels: libr4d,libref,spechub` + `draft-depth: adaptive`,
  `draft-depth-load: on`; baseline config unchanged (`kernels: libr4d,libref`)
- battery: `BIN=... CFG=... ~/m104/bat104.sh <tag> ~/m114/warm 0`; `:8020` only, killed after
  each row; `:8000` untouched.

TBD after the Mac run.
