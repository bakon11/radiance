# 131 — prefill MoE round 2: `gg_nax_moe_dev_iq2/iq3` (merged tile + s7 decode)

**Branch:** `night/131-prefill-moe2` · **Base:** `mac/metal` @ `55b168b4` (129 merged) ·
**Rollback:** `RADIANCE_MOE_M2=0` (env, read once; restores slice-127 dev kernels unchanged;
`RADIANCE_MOE_QXQ=0` still returns to the per-tile bf16 NAX path).

## 1. Shape and routing

The 22k prompt is scheduled in **6144-token chunks** (T = 6144 × 6 = **36 864 routed rows**,
not 5550: the 127 bench shape under-sizes the chunk and, worse, its LCG routing is degenerate
— min 65 / max 108 rows/expert, zero experts outside 65–108). A temporary in-kernel histogram
(`MOHIST`, host print in a throwaway build; not landed) over the 12 22k chunks of one prompt
shows the real routing is **Pareto**:

```
n:    0    1-8  9-16  17-32 33-64 65-96 97-160 >160     (bucket = routed rows/expert)
    43    81    29     48    52    32     44    55      (typical layer, 384 experts)
rows   0   324   377   1200  2444  2512   5349 22110    (67 % of rows in 55 hot experts)
```

Hot experts run **400–500+ rows** (up to 1852 in 106's probe); ~210 experts are ≤64 rows and 43
are empty. 127's `gg_nax_moe_dev_tile` therefore stages the weight tile once per BM64 row chunk:
a 450-row expert decodes the same 128-row weight tile ~7× per call, and the 127 bench shape
(hidden by the degenerate 65–108 routing) hid that.

## 2. Probes (row bench `~/.hermes/cache/scratch/m131/`, Mac `~/m131/`)

Mode probes on the 127 shape (gate_up iq2, base dev 17.62 ms): staging ~2.24 ms + apply ~5.1 ms
(per 96 padded rows, 8 sg × 256 threads = 25 % of the core's ALU rate: the ilp probe shows
256→1024 threads goes 8.5→35.8 T scalar-FMA/s, one TG/core) + MMA ~4.7 ms (373 TFLOPS) +
barriers ~1.18 ms + xsc/store/misc.

Rejected levers (all measured, gate_up iq2, `bench131*.mm`/`probe*_add.metal`):

| probe | result | why rejected |
|---|---|---|
| merged 64+32 tile (`m2`, one staging pass) | 14.6 ms (1.21×), then 14.1 with s7+vec | kept |
| `s7` parity-folded sign table | −0.28 ms | kept (table is 2 KB) |
| bf16×4 (uint2) stores on full tiles | −0.04 ms | kept (free) |
| merge to 128-row chunks: `pair(64,64)` | **spill: 0.53–0.68×** on >96-row experts | 16 float4 accumulators + cg + wv exceed the 128-reg budget; three variants (probe8/15/16/20) all spill |
| single BM96 tile (8 sg) | 16.15 ms (1.09×) | slower than 64+32 merge (96-row MMA rounds/registers) |
| 512-thread 16-sg cooperative `matmul2d` | 22.7 ms full, MMA-alone 13.2 vs 4.85 | `execution_simdgroups<16>` MMA ~2.7–3× slower in kernel; 32-sg layout is not 128-wide (`64×256` dest, `l<128` n coords overflow) |
| 512-thread single-warp `execution_simdgroup` (32×32×32, 12–16 warps) | bit-correct (same 26 937 diff), 1.39× pure-hot but **1.01–1.15×** on mixed dists | runtime coop coords + per-G wv smem loads eat the 2× thread win; needs N=16 strips for small tiles (future) |
| int32 slice-sum (`isum`) / sum-apply in merged pair | bit-exact, slower / spill | association already differs ≤1 ULP; old slice-FMA apply fits regs |
| parity-folded combo table `uint2[32768]` (256 KB constant) | 19.74 ms **0.89×** | constant cache thrash |
| weight/xsc prefetch into regs | = base | staging is ALU-bound at 8 warps, not load-latency bound |
| BM8 tier | in palette | helps the 81 ≤8-row experts |

## 3. Landed lever (one tile rework, `m2` kernels)

`libr4d/r4d_ds41_ggml_i8.metal` (+281) and `libr4d/r4d_ds41_ggml_metal.mm` (+15):

- `gg_nax_moe_dev_m2_pair<T,BM1>` (BM1 16/32): head BM64 + tail share **one** weight staging
  pass per 128-K block (`>96` rows loop `pair32` chunks of 96 rows; 65–96 rows pair16/32);
  old slice-FMA apply `acc += cg * (wv * xs)` (no `sum[]` array; 1-ULP association diff vs 127's
  sum path), s7 decode, uint2 bf16×4 stores.
- `gg_nax_moe_dev_m2_tile<T,BM>` (BM 8/16/32/64): same s7/vec/apply for ≤64-row experts
  (single staging pass; old tile was sum-apply without s7/vec).
- `kSign7P[128]` folds `kParity128` into the sign table; `gg_w_grp_s7`/`gg_w_tile_s7_2u` drop the
  parity load/shift/or (~12 % of staging ALU); `sm_xsc[128]` covers both sub-tiles.
- Kernels `gg_nax_moe_dev_iq2_m2` / `_iq3_m2`, pipelines `g_pipe_moe_dev_m2[2]`, env
  `RADIANCE_MOE_M2=0` chooses the slice-127 kernels (unchanged code path).

## 4. Row bench old → new (gate_up iq2, 5550 tok × 6 / 384 experts)

| arm | dev ms | total incl `gg_quant_moesort_i8` (0.59 ms) | speedup |
|---|---:|---:|---:|
| slice-127 `gg_nax_moe_dev_iq2` | 17.62 | 18.21 | 1.000× |
| `m2` (`RADIANCE_MOE_M2=1`) | **14.14** | **14.73** | **1.246×** (−19.8 % dev) |

Bitdiff vs 127: **26 937 / 153 446 400 outputs = 0.0176 %**, all ≤1 bf16 ULP
(rel_l2 5.54e-3 on differing elements only, max 3.91e-3), 0 non-finite. Deterministic association
change of the slice-FMA apply; same count for iq2 gate_up (24 116) and the four-shape probe.

On a **realistic skewed distribution** (bucket means from MOHIST above, same T = 33 900 rows):
base 18.43 → `m2` 17.09 ms (**1.078×**) — this matches the engine A/B (−8.6 %) and is the right
predictor for the real Pareto routing. Enumeration of synthetic routing shapes:
narrow 65–108 (127 bench) 1.246×, Poisson 1.23×, 128–165-row experts 1.07×, power-law skew
1.02×, single 33 300-row expert 1.40× (pair32-chunk loop).

## 5. Engine A/B at 22k (`:8020`, same binary, fresh serve per arm)

`~/m131/ab131.sh` (daily config + `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc 2337 then
22k prompt 22 202 tok, `max_tokens 4`, greedy, thinking off; `:8000` daily untouched, `:8020`
killed after each arm). Two arms: `RADIANCE_MOE_M2=1` (a) vs `0` (b).

| chunk (6144 tok) | `m2=0` moe ms | `m2=1` moe ms | Δ |
|---|---:|---:|---:|
| 1 | 1005.8 | 918.6 | −8.7 % |
| 2 | 971.9 | 898.8 | −7.5 % |
| 3 | 980.4 | 894.1 | −8.8 % |
| 4 | 885.7 | 802.9 | −9.3 % |
| mean | **961.0** | **878.6** | **−8.6 %** |

Per-shape (chunk 3/4, matched): iq2 gate_up 600.0→555.4 / 531.6→483.3 ms (−7.4 / −9.1 %),
iq2 down 295.4→269.1 / 255.9→232.0 (−8.9 / −9.3 %), iq3 gate 51.5→46.7 / 66.0→59.5
(−9.3 / −9.9 %), iq3 down 25.0→22.8 / 32.2→28.1 (−8.8 / −12.7 %).
Chunk pos-sum −70…−85 ms per chunk (−2.6 %); `prompt_ms` 12 813.9 → 12 493.5 ms (−2.5 %);
doc 2002.9 → 1931.6 ms (−3.6 %); the 120-call tail block is flat 146.2 vs 146.0 ms.
**Goal ≥25 % family / ≥8 % chunk was NOT met** (measured −8.6 % / −2.6 %): on the true Pareto
routing only 32/384 experts sit in the 65–96 merge band, 210/384 are ≤64 rows (only the s7/vec
delta applies) and 67 % of rows are in 55 hot experts that are capped at 96 rows/pass because
128-row pairs spill registers. The 127-shape bench (1.246×) overstates the engine because its
LCG routing is degenerate.

## 6. Kbench / exactness (`~/m131/kb131.sh`, final build 13:49)

rows_ggml 22/22 (1.824e-6), rec78 40/40 (4.418e-5), rec91c_attn_m3 56/56 (1.635e-4, 4 vacuous),
rec91c_attn 144/144 (4.236e-4, 4 vacuous), rec74 29/30 + `--op index` 10/10 (pre-existing
`mhc_mix hc=8` exact fail, same with `RADIANCE_MOE_M2=0`), rec93b_prefill 16/16 (7.390e-3),
rec97_nax_i8 4/4 (7.390e-3), rec113_dec256 8/8 (1.652e-5), rec116_slots 8/8 (7.785e-5) —
**identical floors to 127/128/129**, and `RADIANCE_MOE_M2=0` gives the same rec93b/rec97 values.
Row-bench diff is the bit-level exactness evidence (§4); engine 22k spec-OFF content hashes for
`RADIANCE_MOE_M2=1` vs `0` are in §6.1 (added in review fix 131-fix).

### 6.1 Engine 22k spec-OFF content hashes (review fix 131-fix)

Quiet `:8020`, daily config with spec off (`num-speculative-tokens: 0`, `draft-hybrid: off`,
`draft-depth: fixed`), fresh serve per arm, doc 2337 then 22k prompt 22 202 tok, `max_tokens 16`,
greedy, thinking off (`~/m131fix/row131.sh`, the 135/136 row convention). Hashed string =
`choices[0].message.content` (md5 prefix, length); `:8000` daily untouched throughout (qwatch
`max_requests_running` 0.0, `nonzero_samples` 0, `engine_steps_total` delta 0.0 in all 12 arms;
`already held` 178.2–181.5 GiB).

**On 131's own tree** (`night/131-fix` @ `ac687950` code = 131 `c39f081e`; clean build,
`bin/radiance` sha256 `74aecd84…`, `libr4d.so` `325a6851…`):

| arm | run | 22k content len | md5 | doc md5 |
|---|---|---:|---|---|
| `RADIANCE_MOE_M2=1` (m2 kernel) | e1 / e2 | 98 | `17b28504` | `60676ab8` |
| `RADIANCE_MOE_M2=0` (slice-127 tile) | f1 / f2 | 78 | `8968a114` | `60676ab8` |

**Arms differ** at 22k greedy 16 tokens: `M2=1` → `17b28504` (len 98), `M2=0` → `8968a114`
(len 78), each **same-arm repeatable** (2/2 fresh serves byte-identical; doc `60676ab8` in all
runs). This is the known consequence of the row-bench ≤1-ULP association drift (§4): 0.018 % of
MoE outputs move by ≤1 bf16 ULP, and the greedy continuation re-baselines (baseline `8968a114`,
new `17b28504`); kbench tolerances unaffected (§6).

**On the current `mac/metal` tip** (`4176c766` = `f0d1aeeb` merge 138-fix + MEMORY note, with
131 + 134/135/136/137/138/141 on top; clean build, `bin/radiance` sha256 `63544e6d…`,
`libr4d.so` `c8312665…`, `r4d_ds41_ggml_i8.metal` `7834d10b…`, `r4d_ds41_ggml_metal.mm`
`02461261…`): default knobs take 137's `q128` kernel before `m2` (`pmoe = q128 ? … : m2 ? …`),
so plain `M2=1` (a1/a2) and `M2=0` (b1/b2) both run q128 (lossy, rel_l2 ~1.9e-2) → both
`8968a114` (len 78, repeatable). With `RADIANCE_MOE_Q128=0 RADIANCE_MOE_HOT=0` to isolate 131's
knob, `M2=1` (c1/c2) and `M2=0` (d1/d2) both give `17b28504` (len 98; 22k `prompt_ms` mean
10 460.4 vs 10 853.6 ms, −3.6 %). So the M2 arm flip is visible on 131's own tree; on the
current tip the later layers (135 dense K128 on; q128 off here) change the surrounding
arithmetic and both isolated arms land on `17b28504`.

## 7. Skipped / risks / next

- **Skipped:** full six-prompt quiet battery (22k spec-OFF content hashes added in 131-fix, §6.1);
  iq3/down row bench (covered by engine arms and the same templates); pair64 with a register
  squeeze (e.g. acc in smem) not done.
- **Risk:** ≤1 bf16 ULP association drift on 0.018 % of MoE outputs is a deterministic
  re-baseline; greedy 22k continuations **do** flip: 131 tree `M2=1` md5 `17b28504` (len 98) vs
  `M2=0` md5 `8968a114` (len 78), each same-arm repeatable (§6.1; kbench tolerances unaffected).
  New path only triggers under the same `useq` gate as 127 (device i8 activation + `RADIANCE_MOE_M2≠0`).
- **Next lever:** hot-expert kernel that stages the 128-K weight block once and consumes many
  row chunks (needs an accumulator store), or the 512-thread warp kernel with N=16 strips for
  small tiles (measured 1.39× on pure-hot, 1.01–1.15× mixed).
- **Files:** `libr4d/r4d_ds41_ggml_i8.metal` (+281), `libr4d/r4d_ds41_ggml_metal.mm` (+15).
  Evidence host `~/.hermes/cache/scratch/m131/` (`bench131*.mm`, `probe*_add.metal`, `g4.mm`,
  `g33.mm`, `w1.mm`, `lay33.mm`, `ab131.sh`, `kb131.sh`, `prof131_s4a_m21.log`,
  `prof131_s4b_m20.log`, `prof131_hist_m21.log`, `kb131_final.log`), Mac `~/m131/`; review-fix
  131-fix hashes host `~/.hermes/cache/scratch/m131fix/` (`row131.sh`,
  `row131fix_{a1,a2,b1,b2,c1,c2,d1,d2,e1,e2,f1,f2}.log`, `qwatch_row_*.json`,
  `row131fix_results.txt`, `gate2.json`), Mac `~/m131fix/`.
- Mac state left: shared tree `~/ai/src/radiance-mac` synced with the branch and built
  (`build/radiance_home/kernels/libr4d.so` 13:49, `build/bin/radiance` 13:32); `:8020` dead;
  `:8000` daily untouched; no broad pkill; `mac_free_131` touched after the last Mac command.
  131-fix left: shared tree rebuilt at the 131 tree (`libr4d.so` 01:40, `radiance` 01:42, clean
  build), `:8020` dead, `:8000` daily untouched.
- Code gate **`19c5ac9ca75cb590` PASS** on the branch working tree (build-host 202 tests green after the
  known ccache `__FILE__` trap: `text_test`/`quant_test`/`recipe_test` objects rebuilt with
  `CCACHE_DISABLE=1`; build-mac, smoke-mac). Final gate on this commit:
  **`b555fdd2195acb34` PASS** on `c39f081e` (27.9 s: build-host 202 tests, build-mac 5.1 s,
  smoke-mac ok). 131-fix gate: **`1e91c697ab150d21` PASS** on the working tree (docs-only:
  build-host 202/202 after the same ccache `__FILE__` rebuild of the three objects, build-mac
  5.7 s on the shared 131-tree build, smoke-mac `radiance-on-mac-ok`).
