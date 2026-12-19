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

## Result

(filled by the slice)
