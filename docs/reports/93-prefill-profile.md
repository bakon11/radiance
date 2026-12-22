# 93 — Prefill compute II profile (doc 2337)

Raw dumps (host `~/.hermes/cache/scratch/m93/`): `prof_final.log` is this tree (slice 93, final);
`prof_doc1.log` is the pre-change baseline on this branch (dense/MoE tile + mh4 scalar); `prof_A2.log`
is the mid-change dump (before mh8 attention). On the Mac they live under `~/m93/`.

Method: config copy of `deploy/mac/mac-daily.yaml` with `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`,
single `doc_prompt.txt` request `max_tokens=1` on `:8020`; first dump taken after the prefill step.
`--profile-ops` restores per-op synchronisations (transcript line: "not comparable with an
unprofiled run"); absolute ms are inflated, shares and the three dominant families are the signal.
The profile table also sums small negative `dev` event-pair rows (sub-resolution pairs); the
dump's own `total` is 4157.817 ms (`prof_final.log`), and the 35 rounded family rows in
`prof_final_fams.txt` sum to 4157.9 ms (0.1 ms rounding).

## Final tree family totals (doc 2337 prefill step; dump total 4157.817 ms, rounded rows 4157.9 ms)

| family | ms | calls | note |
|---|---:|---:|---|
| `moe_gemm_ggml` | 1414.4 | 160 | iq2/iq3 expert gate_up + down, matmul2d half, BM64×BN128, expert-grid |
| `gemm_nt_ggml` | 893.0 | 1124 | dense q8_0/q5_K/q6_K, matmul2d half **with dense hi+lo compensation** |
| `attn_sparse_sink` | 875.5 | 80 | scalar window/compressed attention, mh8 (8 heads/TG, half q/e4) |
| `gemm_nt` | 180.4 | 50 | bf16 dense (`dspark.fc` 103.6 ms is the top row) |
| `moe_scatter` | 137.7 | 80 | |
| `gemm_nt_f32` | 126.5 | 86 | |
| `index_score` | 118.7 | 80 | |
| `index_topk` | 115.8 | 80 | |
| `embed_lookup_planes` | 75.2 | 4 | host row, u4/f16/i8 -> bf16, 8 CPU threads |
| `embed_lookup_ggml` | 72.3 | 2 | q6_K token_embd gather |
| `mhc_mix` | 69.9 | 160 | |
| `rope_rows_roundtrip` | 28.0 | 104 | |
| `mhc_post_collapse_rmsnorm` | 23.7 | 156 | |
| `moe_gather` | 22.6 | 80 | |
| other (remaining 21 families, < 25 ms each) | 4.2 | — | stream_gate_add, index_candidates, swiglu_clamped, mhc_post, cast, ... (raw rows; includes the small negative event-pair rows) |
| **total** | **4157.9** | | sum of all 35 rounded family rows; dump `total` 4157.817 (±0.1 rounding) |

Top individual rows (same dump): `gemm_nt N=5120 K=15360` 103.6 ms; `embed_lookup_ggml token_embd`
72.3 ms; `embed_lookup_planes` 39.7 + 35.4 ms; `moe_gemm_ggml N=4608 K=5120 iq3_xxs` 34.6 ms;
`moe_gemm_ggml N=4608 K=5120 iq2_xxs` 25–30 ms per layer (38 iq2 + 2 iq3 layers).

Baseline on this branch before slice 93 (`prof_doc1.log`, same method): sum 4389.9 ms, dominated by
`moe_gemm_ggml` 1404.4, `embed_lookup_planes` 962.1, `gemm_nt_ggml` 670.8, `attn_sparse_sink` 426.7
(mh4 scalar) and `gemm_nt` 180.6; `gemm_nt_f32` 126.5, `moe_scatter` 136.0. The 90-tree report
numbers (12,650 ms profiled) predate the 91 line and are not comparable. Note baseline `prof_doc1`
was taken before the final attention choice; the 91d baseline quiet prefill is 254.86 tok/s.

## What slice 93 changed / why the profile looks like this

- Dense (`gemm_nt_ggml`): Metal 4 `matmul2d` descriptor 64×128×32, 4 simdgroups, 128 threads;
  q8_0/q5_K/q6_K decoded to half in shared tiles. Half weight rounding drifts the doc-2337 battery
  continuation (tokens differ from `m90_battery.json`); a second MMA on the weight residual
  (`hi + lo`, 20 KiB shared) restores six byte-identical contents. It is the larger dense cost in
  this table (893 ms vs 671 ms uncompensated).
- MoE (`moe_gemm_ggml`): `matmul2d` 64×128×32 per expert, 2D grid `(N/128, n_expert)`, one
  threadgroup loops the expert's 64-row blocks; weights decoded to half once per 64-row block.
  Runs uncompensated (`kCompMoe=false`, no second shared tile) — with dense compensated the six
  battery contents stay byte-identical. Removing the unused second shared tile and its stores was
  the MoE occupancy win here.
- Attention (`attn_sparse_sink`): Metal 4 tensor attention (descriptor 16/32, bf16, online softmax)
  was **2.4× faster in the row bench** (`m93/test_attn_nax`) and cut this row to 427 ms, but its
  reduction order changed the doc-2337 battery text; its kernels and pipeline were removed from
  the tree in 93b (no compiled dead code). Scalar `mh4` was
  specialised to float q with the same arithmetic (`1265 ms`), then an `mh8` kernel (8 heads/TG,
  half q/e4, NKMAX 640, 32,448 B shared) brought it to 875 ms without changing outputs.
- `embed_lookup_planes`: DeepSeek Engram table is 103 GiB mapped (`u4` codes, `f16` scale,
  `i8[16]` table); libref's scalar OpenMP loop is slow on this Mac. Added host row
  `host_embed_planes_ds41` (libr4d rows, `RAD_DOMAIN_HOST`, priority 60, guarded by `n_embd=256`,
  `group=32`, `dtype=bf16`) with a u4/f16/i8 fast path over 8 std::threads; exact same
  `v * scale * mult` and one bf16 rounding. 962 → 75 ms (page-cache dependent; cold mapped pages
  can still cost up to ~1 s).
- MSL4 strictness: explicit `thread`/`device` qualifiers added to existing ggml/attn helper params
  so the same source compiles under `MTLLanguageVersion4_0`; no arithmetic change.

## Quiet measurements on the slice-93 tree (`:8020`, TF `requests_running` 0 pre/post; TF token counters unchanged)

- Battery `bat_mh8.json`: `START 2026-12-22T11:28:51Z` / `END 11:29:04Z`. Six contents
  byte-identical to `m90_battery.json`. doc prefill `2337 / 4413.2 ms = 529.5 tok/s`; doc decode
  `128 / 3507.2 = 36.50 n/ms` (≥ 34.0 floor); code 128 `128 / 2586.6 = 49.48 n/ms` (≥ 33 floor).
- long4k `long4k.json`: `START 11:30:52Z` / `END 11:31:23Z`; `5414 / 11030.8 ms = 490.81 tok/s`
  (prompt built as first 15000 chars of docs/*.md as in `d91_long4k.py`).
- 11k `p11k.json`: `11015 / 20412.0 ms = 539.63 tok/s` (prompt first 36000 chars as in
  `d91_11k.py`, max_tokens 1 turn-1 probe).
- Targets 1000 / 1100 / 1000 sought are **not met** on this tree: prefill gains are ~1.5–1.8× over
  91d, not 3.9×; remaining dominant costs are still MoE 1.41 s, dense 0.89 s and scalar attention
  0.88 s, and compensated dense + scalar attention were needed for the byte-identical battery.

### 93c quiet re-measure on the 93b tree (same six contents; no kernel changes)

Same `mac_battery.py`, same six contents, `:8020` up only for each run and killed after; TF
`:8000` never stopped/restarted. Quiet rule: `tensorfold:requests_running` == 0 at pre / start /
end (sampled every 0.2 s during the run, max observed 0; TF's authenticated `/v1/models` polls
from 192.168.1.215 continue but no inference request is running). Six contents byte-identical to
`m90_battery.json` in all five rows (`cache_n=0` for doc).

| run | warmups | quiet window UTC | doc 2337 prefill | doc decode A | code 128 A |
|---|---|---:|---:|---:|---|
| `bat93c2` | none | `15:57:18Z` → `15:57:34Z` | `2337/7488.0 ms = 312.10 tok/s` | `128/3569.6 ms = 35.86 n/ms` | `128/2627.8 ms = 48.71 n/ms` |
| `bat93c3` | 2 doc rows same serve | `16:00:07Z` → `16:00:28Z` | `2337/4332.8 ms = 539.37 tok/s` | `128/3567.0 ms = 35.88 n/ms` | `128/2645.1 ms = 48.39 n/ms` |
| `bat93c4` | 2 doc rows same serve | `16:03:26Z` → `16:03:47Z` | `2337/4330.8 ms = 539.62 tok/s` | `128/3618.2 ms = 35.38 n/ms` | `128/2671.4 ms = 47.92 n/ms` |
| `bat93c5` | 2 doc rows same serve | `16:07:13Z` → `16:07:34Z` | `2337/4334.1 ms = 539.22 tok/s` | `128/3625.7 ms = 35.30 n/ms` | `128/2673.1 ms = 47.88 n/ms` |
| `bat93c6` | 2 doc rows same serve | `16:24:21Z` → `16:24:45Z` | `2337/4334.4 ms = 539.21 tok/s` | `128/3605.6 ms = 35.49 n/ms` | `128/2671.0 ms = 47.92 n/ms` |

These five rows were taken in the post-reboot memory state (`already held` 324.35–327.10 GiB /
`elastic` ~155–166 GiB) — the same BAD-budget state documented in
`docs/reports/92c-decode-closeout.md` "Memory state" (`already held` 326.96 GiB / elastic ~155 GiB
gave 16.3 s doc prefill; a transient 220 GiB anonymous touch demoted the cache to inactive, and
the final serve started `already held` 152.88 GiB / elastic 331.94 GiB). In these pre-demote rows,
no-warmup `bat93c2` was cold post-reboot (`312.10` tok/s, matching 93b's 300–330 observation);
two same-serve doc-length warmups (`max_tokens=1`; serve log prompt=2337, first cold 7.4 s,
second prefix-hit 0.21 s) bring prefill to 539.21–539.62 tok/s (≥529.4 floor), measured doc row
`cache_n=0`. **Decode floors were missed in every pre-demote quiet row:** doc decode 35.30–35.88
(floor 36.4) and code 128 47.88–48.71 (floor 49.4).

### 93c follow-up — memory-state demote re-measure (same tree, no kernel changes)

Same `mac_battery.py` and quiet rule (`requests_running` 0 at start/end, sampled max 0; TF
`:8000` never stopped/restarted). With no `:8020` serve and TF quiet, the transient 220 GiB
anonymous touch (`python3` mmap: map, touch every 16 KiB page once, release) was repeated because
the first pass left `already held` 317.95 GiB (>300): second pass 171.30 GiB / elastic 313.51,
third pass 154.79 GiB / elastic 330.03. The fourth serve (no new touch) started `already held`
155.38 GiB / elastic 329.44 — matching 92c's good state (154.57 / 330.25). Serve-log state and
rows:

| run | warmups | serve `already held` / `elastic` | quiet window UTC (start → end; pre) | doc 2337 prefill | doc decode A | code 128 A |
|---|---|---:|---|---:|---:|---:|
| `bat93d1` | none | `317.95 GiB` / `166.86 GiB` | `16:46:40Z` → `16:47:04Z` (pre `16:46:08Z`) | `2337/13497.6 ms = 173.14 tok/s` | `128/3621.8 ms = 35.34 n/ms` | `128/2678.4 ms = 47.79 n/ms` |
| `bat93d2` | none | `171.30 GiB` / `313.51 GiB` | `17:06:09Z` → `17:06:24Z` (pre `17:05:36Z`) | `2337/5313.2 ms = 439.85 tok/s` | `128/3551.2 ms = 36.04 n/ms` | `128/2625.6 ms = 48.75 n/ms` |
| `bat93d3` | 2 doc rows same serve | `154.79 GiB` / `330.03 GiB` | `17:08:37Z` → `17:08:50Z` (pre `17:08:03Z`) | `2337/4330.0 ms = 539.72 tok/s` | `128/3484.5 ms = 36.73 n/ms` | `128/2566.2 ms = 49.88 n/ms` |
| `bat93d4` | none | `155.38 GiB` / `329.44 GiB` | `17:10:13Z` → `17:10:27Z` (pre `17:10:03Z`) | `2337/4406.3 ms = 530.38 tok/s` | `128/3484.7 ms = 36.73 n/ms` | `128/2566.1 ms = 49.88 n/ms` |

**All three floors MET in the no-warmup quiet row `bat93d4`:** doc prefill 530.38 ≥ 529.4, doc
decode 36.73 ≥ 36.4, code 128 49.88 ≥ 49.4; six contents byte-identical to `m90_battery.json`,
doc `cache_n=0`. The two-warmup row `bat93d3` also meets all three (539.72 / 36.73 / 49.88).
No "no regression" claim is made for the pre-demote rows; it is supported by `bat93d4`, which
meets all three floors. The memory-budget artifact is confirmed: same tree and `~/mac_battery.py`
return to pre-reboot levels (93: 529.49 / 36.50 / 49.48; `bat93d4` exceeds all three). 93's
pre-reboot 36.50 / 49.48 is reproducible/exceeded (36.73 / 49.88). JSONs: host
`~/.hermes/cache/scratch/m93c/bat93d{1,2,3,4}.json` (+ `.quiet.json`, `.tfmon`;
`serve93d_bat93d{1,2,3}.log`, `serve93c_bat93d4.log`), Mac `~/m93b/bat93d{1,2,3,4}.json`.
JSONs for the pre-demote rows: host `~/.hermes/cache/scratch/m93b/bat93c{2,3,4,5,6}.json`
(+ `.quiet.json`, `.tfmon`), Mac `~/m93b/bat93c{2,3,4,5,6}.json`.

## kbench (Mac, libref oracle)

- `rows_ggml.rkb --all-rows --max-cases 1`: 22 checked, 22 passed, worst rel_l2 1.824e-06.
- `rec91c_attn*.rkb` M3/M5/M6/M7 + `rec91c_attn.rkb`: all checked rows passed (worst rel_l2
  3.261e-09 / 2.831e-05 / 4.184e-05 / 2.490e-05; 70/70 on `rec91c_attn`).
- `rec74.rkb --all-rows --max-cases 1`: 30 checked, 29 passed, 1 failed (pre-existing libref
  host `mhc_mix` hc=8 mismatch; unchanged).
- `data/kbench_rows/rec93b_prefill.rkb` — `--all-rows -v` (93b, 8 cases, 16 checked / 16 passed / 0
  failed, worst rel_l2 1.008e-03 on the 93c rebuilt Mac; rerun `~/m93b/kbench93c.log`): dense
  `gemm_nt_ggml` q5_K/q6_K/q8_0 and `logits_gemm_ggml` q6_K at M=68 N=200 K=512/288 (encoded
  native blocks; M=68 = 64+4 and N=200 = 128+72 exercise partial M/N tiles of the Metal 4
  matmul2d kernels); MoE `moe_gemm_ggml` iq2_xxs token and iq3_xxs sorted at M=65 N=200 K=512
  n_expert=24 top_k=24 (T=1560 >= 24*ne -> prefill expert-grid matmul2d); `attn_sparse_sink`
  M=65 H=64 window=16 ratio0 and ratio2 topk16 with `latent_format=e4m3_e4m3_16` (mh8 path,
  nk=16/32 <=640). MoE weights are native U8 blocks drawn from bytes 0..63 so their f16 scales
  stay finite (arbitrary bytes include inf/NaN f16). The checked-in manifest
  `data/kbench_rows/rec93b_prefill.md` lists all 8 cases (op, M/N/K, types, T/n_expert/top_k,
  attention window/ratio/topk/latent_format, operand shapes/dtypes, encodings, seeds).
  Re-record check on the rebuilt Mac: `rad-kbench --home build/radiance_home --kernels
  libr4d,libref --fixture data/kbench_rows/rec93b_prefill.rkb --ref libref --rerecord
  ~/m93b/rec93c_rerec.rkb` prints `recorded 8 case(s) ... (0 dropped)`; `cmp -s` is 0 and both
  files sha256 `17b3a95649c638161ddde1cc4ad12a71d385cf1c9afe5a0a8b2030c2c0a929b1`
  (`~/m93b/rerec93c.log`).

## Risks / limits

- `mh8` (`ds_attn_sparse_sink_mh8_640`) stages q and the E4M3 table in half (`QH=true`):
  E4M3 (3 mantissa bits, exp -9..8) is exact in half; bf16 q is exact only inside half's normal
  range `[2^-14, 65504]` (zero too). The six battery contents stay within that range; models or
  inputs with q outside it can round differently and need `QH=false` (f32 q).
- `r4d_host_embed_planes` now zero-fills token ids outside `[voff, voff+V)` (including `>= V` on
  the whole vocabulary), matching the generic Metal/HIP plane kernels; libref's host reference
  still pre-scans `>= V` as a caller error, so an exact kbench replay of that edge uses the host
  harness, not the reference row.
- The profile ms are synchronized per-op (`profile-ops: true`) and inflated; shares, not
  absolute timings, are comparable with an unprofiled run.
