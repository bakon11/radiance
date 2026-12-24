# 110 — decode launches: probe + glue fusion (slice A)

**Result:** landed a host launch counter + phase-wall probe and cut **−266 Metal dispatches a
decode step** (1,600 → 1,334, −16.6 %) with **six battery contents byte-identical** and
**no prefill regression**; **doc decode parity 39.55 → 39.47 n/ms** — the −266 launches did not
convert to tok/s on this window, so the report's additive 8.2 µs/launch budget does not hold at
this kernel mix. Three families landed, all exact: a fused `rmsnorm_rope_roundtrip` kernel
(3 launches → 1, −100), one-launch `moe_scatter` at decode T (−86) and the DS41
`moe_scatter_inv` / `moe_gather_inv` path (−80). Branch `night/110-decode-launches`, base
`night/109-decode-gemv` @ `3a44f7c8` (109 code `fdcd8d29`), code commit `718e4a92`, gate
**`d9c82487c5caeaa1` PASS** on `718e4a92`, docs gate **`473d417652826736` PASS** on `fae809b3`; no merge.

## Launch audit (probe first)

`rad_metal_dispatch` now counts every dispatch (`rad_metal_launches()` in `abi/rad_metal.h`,
one relaxed atomic in `core/device/metal.cpp`). Two readers:

- `RADIANCE_LAUNCH_PROBE=1` (`core/engine.cpp` rank loop, `core/engine_draft.cpp` `advance_all`):
  one `launch probe:` line per pass and per advance with the dispatch count and the host wall
  (`launch_probe_on()` / `probe_launches()` in `core/runtime/ctx.h`; the rank loop reads the
  counter around `ctx.run_step(b)`, so the line splits by `draft_pass`).
- `--profile-ops` now carries a `launch` column (`core/runtime/ctx.cpp` `dump_profile`,
  measured around `ip.launch` in `core/runtime/issue.cpp`) next to `calls`, so an op whose row
  is a chain of dispatches reads `calls < launch`.

Audit run (doc prompt 2337, `max_tokens 4`, spec ON, `--profile-ops`,
`RADIANCE_PROFILE_EVERY=1`, `RADIANCE_LAUNCH_PROBE=1`, `:8020`, TF `:8000` up; Mac
`~/m110/prof_before.log`, `prof_after.log`, host scratch `m110/`): the decode step is three
passes plus the host advance, and the advance launches nothing on Metal (`step_advance` runs the
host loop after a stream sync):

| part of the decode step | launches @ `3a44f7c8` | launches @ `718e4a92` |
|---|---:|---:|
| trunk / verify pass (`draft_pass 0`) | 1,436 | 1,188 |
| context / history pass (`draft_pass -1`) | 17 | 11 |
| drafter pass (`draft_pass 1`, one DSpark block) | 147 | 135 |
| host advance (`advance_all`, `advance mode 1/2/6/7`) | 0 (host 0.006–0.28 ms) | 0 |
| **per step** | **1,600** | **1,334** |

Op-level profile delta of the same step (1,529 op calls → 1,600 dispatches before): the
multi-launch rows were `gemm_nt_ggml` 562 calls / 282 launches (the 91b `gg_g8` batch already
folds the 320 `attn_output_a.g*` calls into 40), `mhc_mix` 86 / 172 (`part_q` + `fin`),
`rmsnorm_rope_roundtrip` 50 / 150 (norm + rope + quant), `moe_gather` 43 / 129 (clear +
scatter + gather), `moe_scatter` 43 / 129 (count + prefix + place), `mhc_collapse_rmsnorm`
8 / 16. Everything else is 1 launch a call. 91c's "1,593 calls" is the op call count; the real
dispatch count is 1,600 (1,529 op calls + 71 chain launches).

## Families fused / batched (all arithmetic-identical)

| family | before | after | saved |
|---|---:|---:|---:|
| `rmsnorm_rope_roundtrip` | 150 | 50 | **−100** |
| `moe_scatter` (incl. inv) | 129 | 43 | **−86** |
| `moe_gather` / `moe_gather_inv` | 129 | 49 | **−80** |
| **total** | **1,600** | **1,334** | **−266** |

- **`ds_norm_rope_rows_roundtrip`** (`libr4d/r4d_ds41_attn.metal`, pipe `P_NRR` in
  `r4d_ds41_attn_metal.mm`): rmsnorm → rope → quant roundtrip folded into one threadgroup per
  row (256 threads, column `tid + 256k`). The row sum is `ds_rmsnorm_row`'s chain and
  eight-partial order, the normed value is its `f2bf_nq` store, the gptj rope pairs are
  adjacent lanes (`col`, `col^1`) so one `simd_shuffle_xor(1)` carries the partner, and a
  32-column quant block is one warp so `ds_xor_maxf(32, ·)` is `ds_quant_row`'s amax. Dispatch
  in `norm_rope_rt_m` when `gptj && n == head_dim` (one head), even `head_dim`/`off`, `block
  == 32` — both DS41 geometries (kv `n=512 hd=512 rot=64 off=448 block=32 fp8_e4m3`; indexer
  k_norm `n=128 hd=128 rot=64 off=64 block=32 fp4_e2m1`); anything else keeps the 3-launch
  chain. Row name unchanged (`rmsnorm_rope_roundtrip_fp8_bf16` / `_fp4_bf16`), so no new
  kbench row or fixture.
- **`moe_scatter` one launch at decode T** (`libr4d/r4d_ds41_moe_metal.mm`): the row always
  took the block sort's three launches (count, prefix, place) whenever scratch existed. Now
  `T <= 1024` slots takes the one-threadgroup serial sort `ds_moe_scatter` (the kernel's own
  comment: bit-identical to the block sort; the block path stays for prefill T), deleting the
  scratch branch's 2 launches a call.
- **`mw.inv` enabled for DS41** (`arch/deepseek41/deepseek41.cpp`, `expert_inverse` i32
  `[T*top_k]`): the sort is `moe_scatter_inv` (also writes each slot's row) and the gather is
  `moe_gather_inv` (one launch instead of clear + scatter + gather). Rows existed in libr4d
  already; DS41 was the only block leaving `Wire::inv` null. The drafter's own 3 calls (top_k 3)
  keep `moe_scatter`/`moe_gather`.

## kbench (`~/m110f/snap`, `--kernels libr4d,libref`)

- `rows_ggml.rkb` **22/22**, worst `1.824e-06`
- `rec78.rkb` **40/40**, worst `4.418e-05`
- `rec91c_attn_m3.rkb` **56/56**, worst `3.261e-09` (4 vacuous)
- `rec91c_attn.rkb` **144/144**, worst `1.161e-04` (4 vacuous)

All four identical to the 109/101 floors; no new row name → no new fixture. (The fixtures do
not replay `rmsnorm_rope_roundtrip` or the scatter/gather rows — the battery contents are the
exactness evidence for those.)

## Paired quiet battery

TF `:8000` frozen (`SIGSTOP` pid 91151 for the pair, `kill -CONT` after → metrics 200), both
rows `qpre=qmid=qpost=maxq=0`, `:8020` killed after each, no warmup; held **179.22 / 179.35
GiB**, elastic **305.62 / 305.50** (matched window). Base `b3` = `~/m109f/snap` (109 tip),
slice `s3` = `~/m110f/snap`; artifacts `~/m110f/warm/{b3,s3}.{json,quiet.json,log}`, host
scratch `m110/`; UTC 07:02:32→07:03:56Z.

| row | b3 tok/s | s3 tok/s | contents md5 |
|---|---:|---:|---|
| 29x37 | 42.48 | 42.38 | `390e9825` both |
| haiku | 20.57 | 20.53 | `b9744b10` both |
| 17x23 | 55.33 | 55.30 | `78fde286` both |
| hello | 27.42 | 27.32 | `a771e398` both |
| code | 53.95 | 53.88 | `c2f6cbc4` both |
| doc | 39.55 | 39.47 | `1ac81e4f` both |

(`tok/s` = `predicted_n / predicted_ms × 1000`; the JSON's `predicted_per_second` field reads
39.24 / 39.16 for doc.) Doc: `128 / 3236.31 ms` (b3) vs `128 / 3243.15 ms` (s3), draft
205/86 both; doc prefill `2619.5` vs `2604.7 ms`, code prefill `150.9` vs `151.2` → no
prefill regression. Six contents byte-identical to each other and to m90/109.

## Files

- `abi/rad_metal.h`, `core/device/metal.cpp` (counter), `core/runtime/ctx.h`, `ctx.cpp`,
  `issue.cpp` (`launch` column, probe helpers), `core/engine.cpp`, `core/engine_draft.cpp`
  (per-pass / per-advance probe), `core/CMakeLists.txt` (`RAD_WITH_METAL=1` for `rad_core`)
- `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm` (fused norm-rope-roundtrip)
- `libr4d/r4d_ds41_moe_metal.mm` (one-launch scatter at decode T)
- `arch/deepseek41/deepseek41.cpp` (`expert_inverse` wire)
- `docs/reports/110-decode-launches.md`, `tasks/110-decode-launches.md`, `MEMORY.md`

## Risks / open items

- **The launch cut did not buy tok/s** (−266 ≈ 2.2 ms at 8.2 µs/launch): doc 39.55 → 39.47
  (inside the ±0.2 % pair spread). The additive launch floor in `decode-parity.md` §2 is
  therefore not a per-launch constant at this kernel mix — the rest of slice A's −500–800
  target (and +3–4.5 tok/s) needs a direct step-time bench of the remaining rows
  (`mhc_mix` 172 launches, `gemm_nt_ggml` 282, `moe_gemm_ggml` 80) rather than a launch count.
- `mhc_mix` is still 2 launches a call (86 calls / 172 launches): the split `part_q` + `fin`
  arm is the decode path for parallelism; the single-launch `ds_mhc_mix` / `r2` exists but was
  not benched here.
- The drafter's own MoE (`moe_scatter` 3 calls / `moe_gather` 3 calls, top_k 3) still takes
  the 3-launch gather path and is not covered by `mw.inv`.
- No kbench row replays `rmsnorm_rope_roundtrip`, `moe_scatter` or `moe_gather*` on Metal;
  their exactness rests on the six battery hashes (and the kernels' own byte-identical
  comments for the serial vs block sort).
- `--profile-ops` table format gained a `launch` column (any external parser of the table sees
  one more field).
