# 76 — Metal serve: single-rank world, weights, smoke, bench vs TensorFold

**Status:** ready
**Size:** M
**Base:** mac/metal

## Why

DeepSeek-41 on the AMD box runs TP4 with collectives; the Mac is one unified-memory GPU. Serving
needs world_size 1 to collapse collectives to no-ops, the weights loaded from the Flash HF tree
(.rad / safetensors as the Mac loader supports), and a measured comparison before TensorFold on
:8000 is touched.

## What

1. world_size 1 collective collapse (no device-side cross-rank traffic) — confirm `arch_test` /
   `ref_test` still pass on host.
2. Mac weight path for the `ds41-1214-uncensored` daily tree; load check without TensorFold in
   the loop (TensorFold still serves :8000 throughout).
3. One-request serve smoke on a spare port (e.g. :8020) against the Mac's OpenAI-compatible
   endpoint; quote tokens, then bench vs TensorFold on the same prompts.
4. Report the comparison; a cutover plan for :8000 is proposed, not executed in this slice.

## Acceptance

- Gate `radiance-mac` passes.
- Mac serve smoke answer + bench numbers (Radiance Metal vs TensorFold) quoted.
- TensorFold :8000 and AMD :8010 untouched.

## Files

- `core/engine*.cpp` / `core/server/*` (single-rank collapse, weight path)
- `MEMORY.md`
