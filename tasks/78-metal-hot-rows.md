# 78 — Decode-profile hot rows: mhc_mix first (601 ms of a 952 ms step)

**Status:** done (2026-12-19)
**Size:** L
**Base:** mac/metal

## Why

Slice 77 (gemm_nt bf16, gemm_nt_f32, rmsnorm) made prefill ~1.7–1.8× faster but decode only
0.894 → 1.038 tok/s, still ~50× off TensorFold (50–58 tok/s). A `--profile-ops` run on the
slice-77 build (creds: `RADIANCE_PROFILE_EVERY=1 radiance --config mac78.yaml`, log
`~/ai/models/radiance-ds41/mac78-profile.log`; profiling adds synchronisations — not comparable
with an unprofiled run; rows marked `host` include page faults / link reads) shows the
per-token second goes mostly to **slow device rows, not the 23 host-only op types**:

- 1 decode step = **952 ms**, of which `mhc_mix` **600.9 ms / 80 calls** (~7.5 ms for a 5120×4
  tensor × 20 iterations — pathologically slow), `gemm_nt_ggml` 139.5 ms / 562 calls,
  `mhc_post_collapse_rmsnorm`(?) 35.2 ms / 78 calls, rest small.
- Prefill 4.76 s TTFT: `token_map` 1.780 s / 4 calls, `embed_lookup_ggml` 0.565 s,
  `embed_lookup_planes` 0.101 s ×2 (host).

So the next wins are rewriting the slow existing device rows, starting with `ds_mhc_mix`.

## What

1. Quote the per-op profile (decode step and prefill top rows, with its caveat) in the Result.
2. Rewrite `ds_mhc_mix` in `libr4d/r4d_ds41_attn.metal` for decode speed — TensorFold
   `~/ai/tools/TensorFold-src/zig/kernels/metal/deepseek_v41/hc.metal` is the example; find
   why 5120×4×20 iters costs 7.5 ms (likely one threadgroup per row / serial chunks; the
   comment says "one wave a row, chunks in order"). Same row ABI, numerics unchanged.
3. `rad-kbench` on the Mac vs libref for `mhc_mix` (and any other row you touch) — quote rows
   + rel error.
4. If time remains in the slice, take the next profile items: `attn_sparse_sink` (~7.5 ms/call
   in the same table), `gemm_nt_ggml` 139.5 ms/step, `token_map` 445 ms/call in prefill,
   `embed_lookup_ggml`/`embed_lookup_planes`; port the hot host-only rows only if the numbers
   justify (cast, fill, rope_table, kv_store, mhc_post, swiglu_clamped, ngram_ids, qsa_work,
   qsa_tail_store, gather_rows, samplers).
5. Re-run the slice-76/77 smoke + bench on :8020 (copy `mac77.yaml` → `mac78.yaml`; same two
   fresh prompts) and quote before/after. TensorFold :8000 and AMD :8010 untouched; no cutover.

## Acceptance

- Gate `radiance-mac` PASS; Mac `rad-kbench` output quoted.
- Per-op profile quoted; fresh-prompt bench numbers quoted (prefill s, decode tok/s).
- No HIP-path change; Linux host gate stays 177/177.

## Notes from the first attempt (`deleg_2d9209e4`, stopped mid-way, no commit)

- Worktree was left clean; findings above are from its `mac78-profile.log` run.
- It had also probed a `token_map` / large-buffer offset effect: first touch of a
  multi-GB device buffer at some offsets took ~195–370 ms vs ~0.2 ms warm (`offsetprobe*.mm`
  in hermes scratch) — worth a look if `token_map` is still slow after warm-up.
- `setsid` is not on the Mac; use `nohup … &` with `bash -lc`.

## Result (2026-12-19)

Gate `radiance-mac` PASS, digest `24a0a062cb2a8417` (build-host 177/177 fast tests, build-mac,
smoke-mac `radiance-on-mac-ok`). No HIP-path change; the Linux host gate stays 177/177.

Implementation: `libr4d/r4d_ds41_attn.metal`'s `ds_mhc_mix` was rewritten from the slice-74
form (one 32-thread wave a row walking 1024-column chunks, runtime `hc`, `tot[81]`/`acc[81]`
thread-local arrays) to a 256-thread threadgroup a row, templated on `hc` 2..8 after TensorFold
`hc.metal`: each thread chains its own columns `tid, tid+256, ..`; each simdgroup folds its
partials through the wave butterfly; the eight partials add in order on thread 0, which then
runs the gates and Sinkhorn over the compile-time `cmat`. Same row ABI, strides and binding
(`libr4d/r4d_ds41_attn_metal.mm` changes the threadgroup 32 -> 256). No new rows were added:
`mhc_mix` was already a device row, only its kernel was slow; host-only op types stay 23 and
libref-resolved declared ops stay 279.

**Per-op profile before the change** (`--profile-ops`, `RADIANCE_PROFILE_EVERY=1` on the
slice-77 build, log `~/ai/models/radiance-ds41/mac78-profile.log`; profile-ops synchronises
around every launch, so it is not comparable with an unprofiled run; `host` rows include link
reads and page faults). One decode step (the 952.0 ms delta between two cumulative tables):

| op | calls | total ms | us/call | site |
|---|---:|---:|---:|---|
| mhc_mix | 80 | 600.9 | 7511.3 | dev |
| gemm_nt_ggml | 562 | 139.5 | 248.3 | dev |
| mhc_post_collapse_rmsnorm | 78 | 35.2 | 451.4 | dev |
| rmsnorm_rope_roundtrip | 44 | 20.5 | 466.8 | dev |
| moe_gemm_ggml | 80 | 19.3 | 241.9 | dev |
| embed_lookup_planes | 2 | 18.9 | 9436.5 | host |
| rope_rows_roundtrip | 52 | 18.5 | 356.0 | dev |
| moe_gather | 40 | 17.4 | 435.0 | dev |
| router_scored_topk | 40 | 14.7 | 366.5 | dev |
| attn_sparse_sink | 40 | 12.6 | 315.3 | dev |
| gemm_nt_f32 | 43 | 8.7 | 202.0 | dev |
| gemm_nt | 21 | 8.0 | 380.4 | dev |
| swiglu_clamped | 80 | 7.1 | 89.0 | host |
| moe_scatter | 40 | 7.0 | 175.0 | dev |
| rmsnorm | 44 | 6.8 | 153.8 | dev |
| ds41_rope_rows | 40 | 5.9 | 146.3 | dev |
| rest (stream_gate_add, index_score/topk, entry_store, mhc_collapse_rmsnorm, ..) | | 11.0 | | |

Prefill top rows (2367.0 ms chunk-step delta in the same log): `token_map` **1158.4 ms / 1
call**, `mhc_mix` 535.1 ms / 80 calls (6.69 ms a call), `gemm_nt_ggml` 171.5 ms / 562 calls,
`embed_lookup_ggml` 81.1 ms / 1 call, `attn_sparse_sink` 72.1 ms / 40 calls, `swiglu_clamped`
67.4 ms / 80 (host), `moe_gemm_ggml` 60.4 ms / 80, `embed_lookup_planes` 53.9 ms / 2 calls
(host), then below 36 ms each. The cumulative first tables hold the brief's 1.78 s `token_map`
(3-4 calls), 0.565 s `embed_lookup_ggml` and 0.101 s x2 `embed_lookup_planes` host.

**rad-kbench (Mac, libref oracle).** Row-driven `rec78.rkb` recorded from `ds41.skeleton.rad`
(`--op mhc_mix --max-tok 16 --record`, not committed): `--fixture ~/rec78.rkb --all-rows
--max-cases 0 -v --op mhc_mix` reports `80 checked, 80 passed, 0 failed, 0 skipped, 0 diverged,
0 capped. worst rel_l2 = 4.418e-05`. Device rows (n=5120, hc=4, iterations=20, eps=1e-20,
hc_eps=1e-06, bf16, two weight draws a geometry, tol 6.0e-03):

```
  M=1  rel=4.418e-05 / 5.259e-08  max_rel=1.283e-04  ok
  M=2  rel=1.314e-06 / 9.107e-06  max_rel=2.962e-04  ok
  M=4  rel=9.339e-06 / 1.545e-05  max_rel=2.503e-04  ok
  M=8  rel=1.637e-05 / 2.114e-05  max_rel=3.505e-04  ok
  M=16 rel=1.774e-05 / 7.366e-06  max_rel=4.199e-04  ok
  e.g. mhc_mix n=5120 hc=4 iterations=20 eps=1e-20 hc_eps=1e-06 dtype=bf16 M=16 device
       mhc_mix_bf16 rel=1.774e-05 max_abs=5.969e-05 max_rel=2.822e-04 tol=6.0e-03 ok
```

`--bench` on the same fixture: `mhc_mix_bf16` 259.1-260.2 us a device case for M=1..16 (the
backend's launch floor is 134-135 us of it; the slice-74 kernel was 7.51 ms a call in the
profile). `rec74.rkb --all-rows --max-cases 1 -v --op mhc_mix` replays 4 checked / 3 passed / 1
failed: the device rows pass (hc=4 rel 9.262e-08, hc=8 rel 9.284e-08); the failure is the
pre-existing libref own-host-row exact check at hc=8 (`comb` rel 1.055e-08, tol 0, macOS libm vs
glibc), recorded as an open question.

**Serve smoke + bench (spare port :8020, `mac77.yaml` copied to `mac78.yaml`; no :8000 cutover,
TensorFold :8000 and AMD :8010 untouched).** Smoke: `29*37` -> `1073` (19 prompt / 3
completion, stop); winter haiku -> same 3-line haiku (12 / 23, stop); `17*23` -> `17 multiplied
by 23 is **391` (length at 8 tokens); `Hello` -> `Hello! How can` (length at 8 tokens). Fresh
prompt bench (temperature 0, `cache_n=0`, server restarted before the run):

| prompt | slice 77 (before) | slice 78 (after) |
|---|---|---|
| 29x37 | prefill 4.874 s (3.90 tok/s), decode 1.926 s/3 tok (1.038 tok/s), TTFT 4.876 s, total 6.80 s | prefill 2.951 s (6.44 tok/s), decode 0.759 s/3 tok (2.635 tok/s), TTFT 2.953 s, total 3.71 s |
| winter haiku | prefill 2.104 s (5.70 tok/s), decode 21.077 s/23 tok (1.044 tok/s), TTFT 2.106 s, total 23.18 s | prefill 0.982 s (12.23 tok/s), decode 8.269 s/23 tok (2.660 tok/s), TTFT 0.983 s, total 9.25 s |

Decode is 2.54x faster on both prompts (379.5 / 375.9 ms a step). Prefill is page-fault
sensitive: a second fresh restart gave 3.827 s (29x37) and 2.847 s (haiku), so prefill varies
about 1 s between runs; the stable `mhc_mix` saving is 535 ms per prefill chunk and answers are
unchanged. The remaining decode time is `gemm_nt_ggml` 139.5 ms, the fused rows (~74 ms
together), host `embed_lookup_planes` 18.9 ms and the 23 host-only op types; prefill is still
dominated by `token_map` (1.16 s a call) and `embed_lookup_ggml` (81 ms a call).

Files: `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`, `tasks/78-metal-hot-rows.md`,
`MEMORY.md`. Open questions: pre-existing rec74 libref host exact mismatch (above); `token_map`'s
serve prefill cost is a first-touch/large-buffer effect (its kernel times at the launch floor in
rad-kbench), unresolved; `mhc_mix` now sums in TensorFold lane order rather than the slice-74
chunk order (worst rel 4.4e-5 vs libref, tolerance 6e-3).
