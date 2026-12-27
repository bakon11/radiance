# 79 — Metal launch batching: deferred command-buffer commit per stream

**Status:** in progress (2026-12-19)
**Size:** L
**Base:** mac/metal

## Why

Slice 78 fixed the worst row (`mhc_mix` 7.5 ms → 0.26 ms a call; decode 1.038 → 2.635 tok/s,
379.5 ms/step). What is left is structurally dominated by **one synchronous command-buffer wait
per row launch**: every `mrun` in the four shims (`libr4d/r4d_ds41_{ggml,attn,moe,dense}_metal.mm`)
does `[cb commit]; [cb waitUntilCompleted];`, and the Metal backend's streams/events are no-op
synchronous placeholders (`core/device/metal.cpp`: `m_stream_sync` returns OK with the comment
"every submission already waited for its command buffer", `m_event_wait` a no-op, `m_event_query`
always 1).

The slice-78 profile shows a decode step calling ~850 rows (gemm_nt_ggml 562 calls, mhc_mix 80,
mhc_post_collapse_rmsnorm 78, rmsnorm_rope_roundtrip 44, moe_gemm_ggml 80, host lookups …), and
`rad-kbench --bench` reports a ~134–135 µs floor per device case. 850 × ~135 µs ≈ 115 ms of a
379 ms step is roundtrip, not maths. TensorFold issues work into long-lived command buffers.

## What

1. Add a small batching layer to the Metal backend (`core/device/metal.cpp` + `abi/rad_metal.h`):
   a per-stream open command buffer / compute encoder that the row shims append dispatches to,
   committed at defined points instead of after every row. Proposed shape (adjust if the code
   says otherwise): `rad_metal_encoder(RadStream)` returns the stream's open
   `MTLComputeCommandEncoder` (creating a command buffer + encoder on first use), plus
   `rad_metal_flush(RadStream)` (endEncoding + commit, keep in flight) and the backend keeps the
   pending command buffers until a wait.
2. Make the stream/event vtable honest for in-flight work: `m_stream_sync` (and `m_event_record`
   / `m_event_wait` / `m_event_query` / `m_event_sync` as needed) flushes the stream's pending
   buffer and waits before the engine reads host-visible results; blit paths (`blit_copy`,
   `blit_fill`, `m_memcpy_async` …) must order against pending dispatches (flush first or share
   the buffer). Events must complete in stream order (a recorded event after a flush; `query`
   reports pending until completed).
3. Rewrite the four shims' `mrun` to encode into the stream's open encoder (no per-row
   `commandBuffer`/`commit`/`waitUntilCompleted`). Keep the row ABI, the pipeline selection and
   argument binding as-is. Ordering inside one encoder is Metal's serial compute ordering.
4. Host writes to shared buffers between rows must not race a pending GPU read: wherever the
   engine could write a buffer the host just read on the GPU, the stream must have been synced
   by the engine's own sync calls — check the executor's sync points (rad-graph / exec) and, if
   it writes without syncing, note it and flush where needed.
5. Validate: Mac `rad-kbench` replay (same rows as slice 78 rec78; regressions only) + serve
   smoke + the same two fresh prompts on :8020 (copy `mac78.yaml` → `mac79.yaml`), quote
   before/after (prefill s, decode tok/s, ms/step), confirm answers unchanged (`1073`, haiku,
   `**391`). Key question to answer with numbers: how much of the 379.5 ms step is the per-launch
   wait? A profile after the change (optional) would name the next hot rows.
6. Gate `radiance-mac` PASS; Linux host gate stays 177/177; no HIP-path change; TensorFold :8000
   and AMD :8010 untouched; no cutover.

## Acceptance

- Gate `radiance-mac` PASS; worktree clean; branch `night/79-metal-launch-batching` committed
  and pushed to `fork` (not merged).
- Numbers quoted: kbench, serve smoke, before/after bench, and the share of step time removed.
- Files changed listed; open questions recorded.

## Result (2026-12-19)

Gate `radiance-mac` PASS, digest `10af190150f19652` (build-host 100% tests, 177/177 fast tests;
build-mac passed; smoke-mac `radiance-on-mac-ok`). Linux host gate stays 177/177; no HIP-path
change; TensorFold :8000 and AMD :8010 untouched (spare :8020 server stopped after the runs).

Implementation: `abi/rad_metal.h` adds `rad_metal_encoder` / `rad_metal_flush` /
`rad_metal_dispatch` (one dispatch into the stream's open `MTLComputeCommandEncoder`, with
`dispatchThreadgroups` vs `dispatchThreads` selected by the `threadgroups` flag).
`core/device/metal.cpp` keeps a retained open `MTLCommandBuffer` and compute encoder per
stream, commits it at sync/flush/event points, and retains committed buffers in `pending` until
a wait; a closed `rad_stream_gate` holds closed buffers in `held` and `rad_gate_open` commits
them in order. Blits (`m_memcpy_async`, `m_memcpy_2d_async`, `m_memset_async`,
`m_memcpy_ranges_async`) append a blit encoder to the same open buffer so they order against
pending dispatches; copies outside registered buffers (or not 4-byte aligned) sync the stream
down first and then copy coherent shared memory. Events use `MTLSharedEvent`s: record ends the
encoder, signals and closes the buffer (reusing the last held buffer when no new work lies
between, so a marker does not become a separate empty command buffer with scheduler-jittered
GPU timestamps); wait encodes `encodeWaitForEvent` on the stream's open buffer; query checks a
failed command buffer then reads `signaledValue`; sync waits the HOST_WAIT event's command
buffer; elapsed uses GPU completion times when both buffers completed, else host record stamps.
`m_stream_sync` refuses a closed gate with `RAD_E_STATE` ("closed gate") instead of deadlocking.
All four shims' `mrun` / `metal_launch` now call `rad_metal_dispatch` (dense `threadgroups`,
attn per-row flag, ggml/moe `dispatchThreads`); row geometry, ABI and pipeline selection are
unchanged.

Host-write ordering check: the engine already synchronises before host reads/writes of device
state (`Ctx::host_join` waits `host_touch_ev_` or drains, `host_touch` records/waits the event,
`BatchBuilder` retires ring flights via `rad_event_sync`, `collect_step` syncs `step_end_`
before reading router rows; `route_report` copies device->device in the open buffer and
`route_flush` blits + records `route_done_`). No engine change was needed; CPU-fallback copies
sync the stream first. `build/tests/device_test` event/gate/stream ordering tests pass (including
`a_host_wait_on_a_gated_stream_is_refused_not_a_deadlock`); the full binary still reports 22
pre-existing Metal failures in unrelated cvt/park/pageable-memset checks (below).

**rad-kbench (Mac, libref oracle).** `rec78.rkb --all-rows --max-cases 0 -v --op mhc_mix`:
80 checked / 80 passed / 0 failed / 0 skipped / 0 diverged / 0 capped, worst rel_l2 4.418e-05
(max_rel <= 4.2e-4, tol 6e-3; unchanged). `rec74.rkb --all-rows --max-cases 1 -v --op mhc_mix`
unchanged: 4 checked / 3 passed / 1 failed (pre-existing libref own-host-row at hc=8 `comb` rel
1.055e-08 tol 0; device rows pass at 9.28e-08). `--bench` on rec78: launch floor **2.15-2.55 us**
a launch back-to-back in a batch and **4.12-4.88 us** alone between two events (was 134-135 us);
`mhc_mix_bf16` device case **86.9-98.2 us** for M=1..16 (was 259.1-260.2 us); 40 of 40 device
cases behind a gate.

**Serve smoke + bench (spare :8020, `mac78.yaml` copied to `mac79.yaml`, fresh restart,
cache_n=0).** Smoke: `29*37` -> `1073` (19 prompt / 3 completion, stop); winter haiku -> same
3-line haiku (12 / 23, stop); `17*23` -> `17 multiplied by 23 is **391` (13 prompt / 8 completion,
length); `Hello` -> `Hello! How can`. Fresh-prompt bench (temperature 0):

| prompt | slice 78 (before) | slice 79 (after) |
|---|---|---|
| 29x37 | prefill 2.951 s (6.44 tok/s), decode 0.759 s/3 tok (2.635 tok/s), TTFT 2.953 s, total 3.71 s | prefill 2.683 s (7.08 tok/s), decode 0.294 s/3 tok (6.799 tok/s), TTFT 2.687 s, total 2.981 s |
| winter haiku | prefill 0.982 s (12.23 tok/s), decode 8.269 s/23 tok (2.660 tok/s), TTFT 0.983 s, total 9.25 s | prefill 0.605 s (19.84 tok/s), decode 3.179 s/23 tok (6.920 tok/s), TTFT 0.607 s, total 3.786 s |

Decode is ~147 ms a step (379.5/375.9 -> 147.1/144.5 ms a step; 2.58-2.60x tok/s), so **~232 ms
of the old 379 ms step (61%) was the per-row launch wait** — more than the 850 x ~135 us floor
arithmetic because each host wait also paid scheduling/latency. Prefill is one fresh run and
still page-fault noisy as before (29x37 -0.27 s, haiku -0.38 s); answers are unchanged. The
remaining ~147 ms step is not profiled by op in this slice (optional `--profile-ops` not
captured); 23 host-only op types / 279 libref-resolved declared ops are unchanged from slice 77.

Files: `abi/rad_metal.h`, `core/device/metal.cpp`, `libr4d/r4d_ds41_attn_metal.mm`,
`libr4d/r4d_ds41_dense_metal.mm`, `libr4d/r4d_ds41_ggml_metal.mm`,
`libr4d/r4d_ds41_moe_metal.mm`, `tasks/79-metal-launch-batching.md`, `MEMORY.md`.
Open questions: the pre-existing rec74 libref host exact mismatch above; the next decode hot
rows are unmeasured after batching until a post-change `--profile-ops` table is taken;
`device_test` on Metal still has 22 pre-existing failing assertions unrelated to this slice
(`rad_memcpy_2d_cvt_async` unsupported 18 checks, card-allocation error strings 2, pageable
host memset refusal 2), while its event/gate/stream ordering set passes.
