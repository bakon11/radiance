# 173 — decode attention: split-K matmul2d 16x32x32 decode tile (prototype, NO-CHANGE)

**Branch:** `night/173-attn-splitk` · **Base:** `main` @ `392cbda4` · **Code change:** none (NO-CHANGE with the measured map)
**Rollback:** n/a — the prototype was built behind `RADIANCE_ATTN_DEC_K32=0` (sgmm arm) and reverted; code in `~/m173/proto173.diff`.

## Result

**NO-CHANGE with the measured map; bar missed 2× and the engine step did not move.**
A working split-K matmul2d decode path was built on the prefill K=32 tile (`ds_attn_dec_k32` +
`ds_attn_dec_k32_merge`, 16 heads a threadgroup, lf8 decode on read, f32 `(m, l, 512)` parts with the
`o_rope` fold in the merge, `RADIANCE_ATTN_DEC_K32=0` → slice-121 `ds_attn_dec_sgmm`). Isolated M=4
(s16 sgmm 57.8 µs): best pair total 53.9 µs at splits=20, 56.4 µs at the chosen splits=10 (2 blocks a
TG) — **2–7 % faster, not the ≤ 25 µs bar**. M=5: 57.9 µs vs 76.1 µs sgmm (24 % faster) but the
engine step is flat (45.13 → 45.20 ms, +0.07 ms), tok/step drifts with the token stream
(2.67 → 2.79 on 2/3 reps) and the output is **not bit-exact** (4/131072 bf16 diffs, rel_l2 2.77e-4 at
M=4; engine md5 changed on 2/3 reps). With no speed to bank the drift is not worth the MSL, so the
prototype was reverted (NO-CHANGE); the map below says where the 2× has to come from.

## Isolated bench (`~/m173/bench173.mm`, Apple M5 Ultra, 172's frame)

`ds_attn_dec_sgmm` vs `ds_attn_dec_k32` + `ds_attn_dec_k32_merge` from the tree's
`r4d_ds41_attn.metal`; M=4 H=64 D=512 win=128 topk=512 ratio=2 lf8 NE=22528, fold on
(`o_rope_rot=64`), 20-dispatch medians with a buffer barrier between dispatches. "pair" is kernel +
merge back-to-back in one encoder (the host launch order).

| arm (M=4, fold on, µs) | s4 | s5 | s8 | **s10** | s16 | s20 |
|---|---:|---:|---:|---:|---:|---:|
| sgmm s16 fused (reference) | | | | 57.8 | | |
| new kernel only | 77.5 | 66.6 | 55.3 | 43.3 | 47.5 | 36.8 |
| new merge only | 11.2 | 11.2 | 13.6 | 14.2 | 18.1 | 20.6 |
| **new pair total** | 87.3 | 75.8 | 67.7 | **56.4** | 62.6 | **53.9** |

M=5 (sgmm s16 76.1 µs): pair s4 84.4, s5 77.2, s8 68.0, **s10 57.9**, s12 59.7, s16 68.7, s20 67.1.
Policy picked two 32-key blocks a split (`splits = min(ceil(nblk/2), 10)` → s10 at nk=640, so
M=4 → 160 TGs and M=5 → 200 TGs; s20 was 2.5 µs faster at M=4 but needs more parts than the
existing `attn_dec_parts_max` scratch hook and is 9 µs slower at M=5).

Ablations at M=4 s10 (µs, `~/m173/v_*.metal` source substitutions):

| ablation | kernel | merge | pair | reading |
|---|---:|---:|---:|---|
| full | 43.3 | 14.2 | 56.4 | — |
| `nodec` (lf8 key load/decode → constant) | **17.7** | 14.5 | 33.2 | key read+e4a decode = 25.6 µs |
| `widef` (cached bf16 vector load in place of lf8 decode) | 24.5 | 14.4 | 39.4 | 6.8 µs of the 25.6 is the e4a/byte path; 18.8 is the random lf8 gather |
| `nomma` (16x32x32 `op.run` → adds) | 41.3 | 14.4 | 53.9 | MMA ≈ 2–7 µs, not the issue |
| `p2f` (`P2=false` single-pass bf16 PV) | 41.5 | 14.2 | 55.0 | 2 µs faster, drift 89/131072 rel_l2 9.83e-4 |

**Why the ≤ 25 µs bar was unreachable with this tile (measured, not estimated):**

1. **Even with zero key work the pair is 33.2 µs** (`nodec` 17.7 kernel + 14.2 merge). Prefill's
   `_ws` tile runs 1.45 core-µs per 32-key block-task at M=6144 (164 bench); at M=4 the same body
   takes ~4.4 core-µs a block-task (`nodec` s10 = 320 block-tasks in 17.7 µs on 80 cores) — the
   M≤5 band has 16–200 TGs and no second TG per core to hide the per-block softmax/partial/barrier
   chain, so the 32-head-group split-K buys far less than 5× over the M=4 no-split 118 µs.
2. **Parts traffic alone is 10.5 MB round-trip at s10** (5.26 MB write + 5.26 MB read, f32 ×514 ×
   64 heads × 4 rows × 10 splits): merge measures 14.2 µs = ~370 GB/s read, consistent with 172's
   560–600 GB/s coherent ceiling. At s20 it is 20.6 µs. bf16/f16 parts halve this but change math
   (172 estimated ~12 %).
3. **lf8 decode-on-read is 6× slower than the wide bf16 cache**: `_ws` reads a pre-widened kw
   (single `bfloat4` load a key per 4 dims); the decode path must use `load_key4k` (e4m3 e4a decode
   per byte, 4 byte loads + scale). Widening all `ncbt`=22528 entries costs 0.2–0.36 ms per call
   (172 `nax_m4.log`), so a decode variant would need a compact per-row topk (512) widen.
4. 16 heads/TG already halves the key reads of the 8-head sgmm (16 vs 32 key sweeps a row), and the
   tile is f32-accumulate bit-close (4 bf16 diffs) but not bit-exact; the MMA band was only 2–7 µs,
   so the 6–8× MMA lever does not translate at M≤5.

## Engine A/B (quiet :8020, prototype build vs its own `RADIANCE_ATTN_DEC_K32=0`)

Doc probe 2346 tok greedy 120 × 3 fresh reps (cache 0), `~/m173/out_ab2`. `:8000` stopped, `:8010`
untouched, one engine at a time. (An earlier pair `out_ab` was contaminated by a hung `bench172`
grid-swap kernel still spinning on the GPU from 09:37 — pids 29017/29013, killed 10:20; the clean
pair is `out_ab2`.)

| arm | step ms (3 reps) | med | tok/s (med) | tok/step | md5 (r1/r2/r3) |
|---|---|---:|---:|---|---|
| off `DEC_K32=0` (sgmm) | 44.59 / 45.32 / 45.13 | **45.13** | 59.80 | 2.67/2.73/2.67 | 92257d74 / 53010bc8 / 93ae9b85 |
| on `DEC_K32=1` (prototype, s10) | 44.48 / 45.34 / 45.20 | **45.20** | 61.54 (drift) | 2.79/2.79/2.61 | bef7c062 / 53010bc8 / 4c04db7f |

Step **+0.07 ms** (flat/slightly slower; isolated predicted only −0.03 ms/step from 1.4 µs/call × 40
calls), tok/step **not equal** (drift changed draft acceptance: 2.79 vs 2.67 on r1/r2), md5 changed on
2/3 reps (r2 identical). Bars −0.6 ms step / +1.3 % decode / ≥35 % attn family all missed; the
off arm's md5s equal 172's base row, so the reference path is unchanged.

## Verification / state

- **No MSL/host change in the tip** (`git diff 392cbda4` = docs/tasks/MEMORY only) → no rec173
  fixture needed, all kbench fixtures/floors equal base by construction (MSL math unchanged).
- Smoke on the prototype build with `DEC_K32=0` (base path): `~/m173/smoke173.py` — 4 doc prompts
  coherent, image request completed (`finish=stop`, gen=2) on `:8020`; `~/m173/smoke_out.json`.
- Artifacts `~/m173/`: `bench173.mm`, `bench173`, `v_*.metal`, `r4d_ds41_attn.metal` (prototype),
  `proto173.diff` (full prototype diff), `out_ab/`, `out_ab2/`, `cfg_ab.yaml`, `run173.py`,
  `smoke173.py`, `smoke_out.json`. `:8020` killed, daily `:8000` left **DOWN**, `:8010` untouched.
- Fork `night/173-attn-splitk` pushed; no merge. Gate **`511ade27c0148ae6` PASS** on final tree
  (build-host 198 tests after the known ccache `__FILE__` trap objects `text_test`/`quant_test`/
  `recipe_test` rebuilt with `CCACHE_DISABLE=1`, build-mac 5.1 s, smoke-mac
  `radiance-on-mac-ok`).

## Next lever (to actually hit ≤ 25 µs at M=4)

The 25 µs target needs a **decode-specific matmul2d body**, not the prefill `_ws` template: (a)
process the 4 verify rows in one TG sharing the key gather (4× fewer key reads; 4×4 heads in the
M=16 tile or loop rows over one shared tkey block), (b) fuse no-parts/no-merge (coherent parts or
in-TG spin) or bf16 parts, (c) a compact per-row topk widen (512 entries → kw, 1 MB, ~5 µs) to get
the `_ws` `bfloat4` key load instead of lf8 e4a decode. Isolated numbers for each piece are in the
tables above.
