# 80 — Post-batching profile → the next hot decode rows

**Status:** in progress (2026-12-19)
**Size:** M/L
**Base:** mac/metal (`7f9ef974`)

## Why

Slice 79 removed the per-launch wait (launch floor 134–135 µs → 2.15–2.55 µs batched; decode
2.635 → 6.799 tok/s, 147.1 ms/step). The remaining ~147 ms step has NOT been profiled by op.
Without that table the next row to rewrite is a guess. Prefill also still carries the
unexplained `token_map` cost (~1.16 s/call at 4 calls in slice 78).

## What

1. **Profile first.** Run `--profile-ops` on the slice-79 build on the spare `:8020`
   (`RADIANCE_PROFILE_EVERY=1 radiance --config mac80.yaml`, copied from `mac79.yaml`), with a
   fresh prompt (the 29×37 and the haiku) and quote the per-op table for both the **decode
   step** and **prefill**: calls, ms, device vs host, op label + geometry/weight. Remember its
   own caveat: profiled runs add synchronisations, so compare *within* the profile, not with
   the 147 ms bench number. Save the log on the Mac (`~/ai/models/radiance-ds41/mac80-profile.log`).
2. **Attack the top row.** Rewrite the single largest remaining decode row (whatever the
   profile says — if it is `gemm_nt_ggml` on q5_K/q6_K M=1 matvecs, TensorFold
   `zig/kernels/metal/deepseek_v41/mv*.metal` is the example; if it is a fused row
   `mhc_post_collapse_rmsnorm` / `rmsnorm_rope_roundtrip` or host `embed_lookup_planes`, take
   that). Same discipline as slices 77–78: MSL + Metal shim in `libr4d/`, row table registration,
   kbench fixture/staged check vs libref, worst rel_l2 quoted. Do not rewrite more than fits —
   record the full remaining profile in the Result so the next slice can pick up where this
   one stopped.
3. If `token_map` is still in the top of the prefill table, one bounded probe is allowed
   (e.g. a warm-up/touch of the token_map buffer before serving, or a small timing probe to
   see whether the cost is first-touch or per-call) — record the finding either way; fixing it
   can be the next slice.
4. Validate: Mac kbench replay (rec78 80/80 unchanged, rec74 3/4 with its known libref mismatch)
   + Mac serve smoke + the two fresh prompts on `:8020` (before = slice-79 numbers), answers
   unchanged (`1073`, haiku, `**391`, `Hello! How can`). Gate `radiance-mac` PASS; Linux host
   177/177; no HIP change; TensorFold `:8000`, AMD `:8010` untouched; no cutover. Remember the
   Mac build tree is ONE rsync target (`~/ai/src/radiance-mac`).

## Acceptance

- Gate `radiance-mac` PASS; worktree clean; branch `night/80-metal-post79-profile` committed
  and pushed `fork` (not merged).
- The slice-80 profile table (decode + prefill, ms and calls) is in the Result.
- The top row rewritten with kbench numbers, serve before/after, answers unchanged.

## Result

(filled by the slice)
