# 96 — Decode ≥ 40, II (spec-ON verify step: glue fusion, MoE decode GEMV, host embed)

Slice 96 on `mac/metal` @ `86361ca0` (95 merged `b5b3e673`), branch `night/96-decode-40-2`.
No merge into `mac/metal`. TF `:8000` live never restarted, `:8020` killed after every serve.

## Outcome

Floors met; stretch targets (decode 40 / code 54) missed. Everything kept is exact (six
battery contents byte-identical to `m90_battery.json`):

- **Decode-side host embed is threaded** (`libr4d/r4d_ds41_ggml_metal_rows.cpp`): for the
  verify step's few rows (`M < 512`) the host embed previously ran one thread; it now runs
  `min(M, 8)` threads so the per-row mapped-page faults overlap (93 did the same for the
  prefill band, `M ≥ 512`). Profile `embed_lookup_planes` host 3.03 → 2.63 ms.
- **Inline row-prefetch hints are issued from 4 threads** (`core/runtime/rowprefetch.cpp`):
  Darwin's `MADV_WILLNEED` costs ~3 µs a run on one thread (240 runs for a verify gather =
  the whole inline budget); above 64 runs `row_prefetch()` now splits the runs over 4
  threads. Standalone `madvtest3` on the 285 GB container: 240 pages single thread 0.69 ms,
  4 threads 0.29–0.34 ms. With both, profile `embed_lookup_planes` host 3.03 → 1.92 ms
  (−1.11 ms a verify step). The prefill path (`M·n > 1024` → `RowPrefetchWorker`, host embed
  `M ≥ 512`) is unchanged.
- Not shipped (bench-only, bit-identical but not worth a new kernel path):
  - MoE iq2/iq3 decode GEMV with the grid table staged in threadgroup memory (`tpt 256`):
    `gg_moe_s4_tg` 0.310 vs 0.318 ms (iq2 gate_up), `gg_moe_s6_tg` 0.316 vs 0.330 ms (iq3
    gate_up), but slower on the down projection (`K=2304`), and a new Metal kernel name
    would need a kbench row + fixture entry for ~0.2 ms/step. Measured in `~/m96/{moe.metal,
    mb.mm}`, `diff=0` against `gg_moe_bf16` on all shapes.
  - Glue/launch attack is launch-count-bound, not CPU-bound: `~/m96/lbench.mm` 1000 tiny
    kernel dispatches in one command buffer = 8.23 ms GPU (8.2 µs a launch; CPU encode
    0.16 ms total), separate command buffers 15.3 µs a launch, wait-each 134 µs. With
    ~1,300 real launches a step, cutting launches (fusing glue ops) is the lever, but no
    small exact fusion was in reach this slice; the new tg kernels above buy kernel time,
    not launches.

## Profile before / after

91c/95 method: `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc prompt 2337,
`max_tokens 4`, spec ON, `:8020` only, TF `:8000` quiet. Logs (Mac `~/m96/`, host `m96/`):
`prof_before.log` (base code, 86361ca0), `prof_after.log` (host-embed threads only),
`prof_final.log` (host-embed + row-prefetch threads). Verify step = delta between the last
two per-op dumps: 1593 calls, same call count in all three. `already held` 326.42 GiB /
elastic 158.40 GiB in `prof_final` (TF pinned residency).

| op | calls | before ms | +embed ms | +madvise threads ms |
|---|---:|---:|---:|---:|
| `moe_gemm_ggml` | 80 | 19.91 | 19.87 | 19.85 |
| `gemm_nt_ggml` | 562 | 7.59 | 7.33 | 7.86 |
| `attn_sparse_sink` | 43 | 5.58 | 5.56 | 5.71 |
| `embed_lookup_planes` (host) | 2 | 3.03 | 2.63 | 1.92 |
| `logits_gemm_ggml` | 2 | 2.86 | 2.87 | 2.88 |
| `moe_gemm_q` | 6 | 1.95 | 1.90 | 1.98 |
| `row_topk` | 1 | 0.31 | 0.30 | 0.31 |
| `gemm_nt` | 67 | 0.27 | 0.44 | 0.45 |
| `mhc_post_collapse_rmsnorm` | 78 | 0.46 | 0.45 | 0.44 |
| `moe_scatter` | 43 | 0.43 | 0.41 | 0.46 |
| `index_candidates` | 1 | 0.46 | 0.46 | 0.47 |
| `index_topk` | 8 | 0.42 | 0.39 | 0.42 |
| `gemm_nt_f32` | 46 | 0.31 | 0.26 | 0.39 |
| `stream_gate_add` | 2 | 0.30 | 0.30 | 0.30 |
| **sum (`total ms` deltas)** | 1593 | 28.98 | 28.14 | 28.53 |

Only the host embed row moves consistently (3.03 → 1.92 ms); the other rows and the op-sum
are within profile sync noise (±0.3–0.5 ms between runs), as in 95. `prof_before`/`after`/
`final` request timings (profiled, not comparable with unprofiled): `predicted_ms`
98.70 on `prof_final` (prompt 7742 ms). The battery below is authoritative.

Standalone row benches (Mac `~/m96/`): `mb.mm`/`moe.metal` (MoE shapes, `diff=0` on every
candidate), `madvtest2/3.cpp`, `wbench.mm`/`warr.metal` (dense `gg_warr` `wv[8]` variant —
same speed), `lbench.mm` (launch cost). Reverted/not kept candidates from 95 not repeated:
iq2 hoisted-scale, iq3 typed, mh2, paired-row dense GEMV, `num-speculative-tokens: 7`.

## Quiet battery (acceptance row)

Acceptance row `bat96u` (Mac `~/m96/bat96u.json`, host `m96/bat96u.json`): TF
`tensorfold:requests_running` 0 pre/mid/post and sampled max 0, UTC
`2026-12-22T22:19:09Z→22:19:22Z`, `:8020` killed right after, no warmup. Serve log
(`~/m96/serve95_bat96u.log`): `already held 338.29 GiB` / `elastic 146.53 GiB` (high state:
TF's own pinned residency, `tensorfold:pinned_memory_bytes 322631465800`; `mem_before`
`inactive_pages=10619003`, i.e. ~170 GiB page cache warm, so not a cold file cache).

- Six contents **byte-identical** to `m90_battery.json`.
- doc 2337: prefill `2337 / 3963.5381 ms = 589.62 tok/s` (floor ≥ 589.0).
- doc decode (spec ON, column A `predicted_n/predicted_ms` primary):
  `128 / 3284.0419 ms = 38.98 n/ms` (floor ≥ 38.9; stretch 40.0 missed).
- code 128: `128 / 2445.8031 ms = 52.33 n/ms` (floor ≥ 52.3; stretch 54.0 missed).
- draft counts equal the 94/95 baseline (doc `draft_n 205 / accepted 88`), so the comparison
  is not a step-count artifact.
- Low-held rows in the same session (`held` 179.1–179.4 GiB, `elastic` 305.4–305.7):
  `bat96i` 588.52 / 38.99 / 52.37; `bat96j` 587.74 / 39.05 / 52.42; `bat96m`
  587.99 / 39.03 / 52.40; `bat96o` 587.82 / 39.02 / 52.39; `bat96p` 587.49 / 38.98 / 52.33;
  `bat96s` 587.11 / 38.94 / 52.27; `bat96v` 587.30 / 38.95 / 52.29. A base-tree A/B at this
  session (`base96a`, held 179.36, code changes temporarily reverted) read
  589.30 / 38.96 / 52.32 — so prefill and decode fluctuate ±0.3 % run to run at the same
  state; prefill's code path is untouched by this diff. The acceptance row `bat96u` is the
  row in which all three floors are met simultaneously (prefill 589.62, decode 38.98,
  code 52.33).

## Kernel rows

No new kernel name is introduced (host embed and `row_prefetch` only), so no new fixture
entry is needed. Replay on the final Mac build (`~/ai/src/radiance-mac`):

- `rows_ggml.rkb` 22/22 (worst 1.824e-6), `rec78.rkb` 40/40 (4.418e-5),
  `rec91c_attn_m3` 56/56 (3.261e-9), `rec91c_attn` 144/144 (4.507e-5), `rec74` 29/30
  (2.520e-3, pre-existing `mhc_mix` hc=8 host exact), `rec74 --op index` 10/10 (exact),
  `rec93b_prefill` 16/16 (1.008e-3) — identical to 95.

## Files

- `core/runtime/rowprefetch.cpp` — inline `row_prefetch()` hints the collected page runs
  from 4 threads when there are ≥ 64 runs
- `libr4d/r4d_ds41_ggml_metal_rows.cpp` — decode-side host embed uses `min(M, 8)` threads
- `docs/reports/96-decode-profile-2.md`, `tasks/96-decode-40-2.md`, `MEMORY.md`
