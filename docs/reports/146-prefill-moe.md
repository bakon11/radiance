# 146 — long-context prefill: MoE wide 64-col warp-active tile (`gg_nax_moe_dev_iq2/iq3_q128w`)

**Branch:** `night/146-prefill-moe` · **Base:** `mac/metal` @ `4059db1e` (145 merged; rebased from
`21e556af`) · **Rollback:** `RADIANCE_MOE_Q128W=0` (restores the slice-137 `gg_nax_moe_dev_*_q128`
kernel; `RADIANCE_MOE_Q128=0` / `HOT=0` / `M2=0` still reach 131/134/127).

**Result.** Landed one NAX MoE tile lever: a **64-column, warp-active Q128 tile** — a 256-thread
threadgroup owns one 64-col weight panel and walks an expert's rows in 128-row chunks; each of the
8 warps runs its OWN `16×64×128` int8 `matmul2d` (`execution_simdgroup`) on the shared decoded
panel and a warp-uniform `m < rows` guard lets idle warps skip the MMA (they still stage the panel).
Idle-warp skip cuts the padded-MMA waste of the 8-warp cooperative tile (per-warp MMA cost is fixed
at 8 warps in the old tile, so a small expert paid a full tile); the per-warp 16-row granularity
also removes tail padding past 128 rows. Panel staging is double-buffered (8 KiB panel ×2,
pitch 144) with one barrier per 128-K block, so next-block staging overlaps current-block MMA in
the idle warps. Same q128 requant / multiply order as slice 137, so arithmetic is expected
bit-identical (integer MMA + same float fma chain per 128-K block).

- **130k `moe_gemm_ggml` family (profile row, same binary `:8020`, profiled 130 099-token prompt):**
  **833.1 → 700.1 ms per 6 144-token chunk = −133.0 ms, −15.96 %** (goal ≥15 % met; stretch ≥25 %
  missed). Per shape: gate_up iq2 517.7 → 435.0 (−15.98 %), down iq2 250.2 → 213.9 (−14.51 %),
  gate_up iq3 43.7 → 34.3 (−21.51 %), down iq3 21.6 → 16.9 (−21.76 %).
- **Whole 130k prompt_ms (unprofiled paired A/B, two fresh-serve batches):** 65 562.3 → 62 498.4 ms
  (**−4.67 %**) and 65 348.6 → 62 490.1 ms (−4.37 %); both on-arm rows run **62.50 s** (≤63 s
  stretch prompt target on this window's 65.6 s base; base was already 65.6 s after 145, down
  from 73.7 s in 142). 22k `prompt_ms` 10 928.2 → 10 356.9 ms (−5.22 %); on-arm stable
  10 373/10 357 (two runs) — no >2 % regression.
- **Kbench floors all pass** (pre-existing rec74 all-rows `mhc_mix` exact miss unchanged); prefill
  fixtures rec93b_prefill 16/16, rec97_nax_i8 4/4 at worst rel_l2 **1.886e-2** (same as slice-137
  q128 value, moe tolerance 3e-2). **No new fixture needed:** the two prefill fixtures exercise the
  i8 MoE op row this kernel runs. No `tools/bench146.mm` committed; the row bench quoted here is
  the engine's own per-op profile table (command below) on the committed `.metal`
  (`sha256 375cc4edcdce7fe948d9771e808d9afc4e006b21c33e36edd57115833358ef97`, verified equal to
  the Mac build's `~/ai/src/radiance-mac/libr4d/r4d_ds41_ggml_i8.metal`).

## 1. Profile first — hot row at base (130k, quiet `:8020`, `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`)

`bash ~/m146/prof145.sh base prof130`; parsed with `python3 ~/.hermes/cache/scratch/m146/parse_prof.py prof_base.log --steps` /
the per-op delta script (archived in `~/.hermes/cache/scratch/m146/`). 130 099 prompt tokens, 21
6 144-token chunks + tail; one profiled 130k request per arm, max_tokens 4, spec ON, thinking off
(`~/m145/prof145.sh`/`run145.py` reused with `D=/Users/hlabs1/m146`).

Per 6 144-token chunk at base (delta step 1, 80 `moe_gemm_ggml` calls = 40 layers × 2 projections):
| shape | type | calls | ms/chunk | avg/call | share |
|---|---:|---:|---:|---:|---:|
| gate_up N=4608 K=5120 | iq2_xxs | 36 | **517.7** | **14.38** | 62.1 % |
| down N=5120 K=2304 | iq2_xxs | 36 | 250.2 | 6.95 | 30.0 % |
| gate_up N=4608 K=5120 | iq3_xxs | 4 | 43.7 | 10.93 | 5.2 % |
| down N=5120 K=2304 | iq3_xxs | 4 | 21.6 | 5.40 | 2.6 % |
| **total** | | **80** | **833.1** | | 100 % |

**Hot row: gate_up iq2** (36 calls × 14.38 ms = 62 % of the family; down adds 30 %; iq3 experts 8 %).

## 2. Why the 8-warp cooperative tile was leaving MMA on the table

Slice 137's full-use micros (`docs/reports/137-prefill-moe-apply.md` §1) measured MPP int8
`matmul2d` cost ∝ number of warps per `op.run`, not outputs: `32×32`, `32×16`, `16×32`, `64×32`,
`64×128` all took the same 1.6 ms at 8 warps (and 3.1 ms at 16); `M=128` cost 2× (64 outputs/lane).
So a `matmul2d` warp covers up to ~1024 outputs (32/lane) in one warp-sequence: a `16×64` tile is a
full per-warp tile, while a small-expert cooperative tile (`BM 8/16/32`, only 1..4 outputs/lane for
BM≤32 with 8 warps) pays the same 8-warp cost as a full `64×128` tile. On the real routing dist
(347 active experts: most ≤64 rows) the old `q128` palette spent `Σ ceil(rows_e/64)` 8-warp ops
per 128-col panel (≈791 per panel per gate_up for 384 experts); a warp-active 64-col tile needs
only `Σ ceil(rows_e/16)` `16×64` warp-sequences ×2 (64-col) panels, ≈ 0.735× of the old warp-ops
at **identical staged bytes** (panels half as wide ×2 as many; same 128-row chunk passes). That
is the predicted ≈26 % MMA cut; with MMA ≈69 % of the family the measured −16 % family lands
where expected (staging/barriers/apply are unchanged or slightly overlapped).

## 3. Landed lever (gated to the existing i8 prefill band)

`libr4d/r4d_ds41_ggml_i8.metal` (+172 lines net): `Q128W_PITCH 144`, `gg_q128_stage64<T>` (64-col
panel, 256 threads: `rw=tid>>2`, `par`/`hf` split the 4 G groups 2+2 across two threads per
column-unit; scale `sm_wsc[64]` written once; cross-parity max via `simd_shuffle_xor 2`),
`gg_q128_w_chunk<T>` (128-row chunk: pre-stage bc 0 into buffer 0, then per bc: active warps
`op.run` `16×64×128` on `buf[bc&1]`, all threads stage next block into `buf[(bc+1)&1]`, load next
x-scale row block into the other xsc slot, one `threadgroup_barrier`), `GG_NAX_MOE_DEV_Q128W_KERNEL`
grid `(N/64, ne)` 256 threads, walking `off[e]..off[e+1]` in 128-row chunks. Apply/store use the
mlx-serve `gather_qmm_int8_nax` destination layout (SM=16, BN=64, GS=128, `execution_simdgroup`):
`fm = ((lane>>1)&3) + (lane>>4)*4`, `fn = (lane&1) + 2*((lane>>3)&1)`, `C[i] i = c*8+r*4` is a
float4 at cols `4*fn+16*c..+3`, row `fm+8*r`; `wv` float4 at `4*fn+16*c`, `xsc[m+fm+8r]`, one
`fma(float4(cg), wv*xsr, acc)` per block (same order as `gg_q128_pair`). 4-element bf16 store with
a scalar fallback for `y_ld % 4 != 0`; requires `N % 64 == 0 && K % 128 == 0` (both model shapes:
N 4608/5120, K 5120/2304).

`libr4d/r4d_ds41_ggml_metal.mm` (+13 lines): pipelines `g_pipe_moe_dev_q128w[2]`
(`gg_nax_moe_dev_iq2_q128w` / `_iq3_q128w`), env `RADIANCE_MOE_Q128W` (default on; read once with
`moe_q128`). Gate `use_w = moe_q128w && moe_q128 && pipe && N%64==0 && K%128==0`; grid width
`N/64` when on, else `(N+127)/128`. Small bands (decode verify `T < 16*ne`, 16/17-token tails) stay
on the old kernels because the whole change is inside the existing i8 prefill band (`mt>=0`,
`T >= 16*ne`, `K % 256 == 0`).

## 4. Engine A/B evidence

**Profiled family row (130k, one request per arm, fresh serve, `RADIANCE_MOE_Q128W=0` vs `1`):**

| shape (per 6 144-token chunk) | q128w off ms | q128w on ms | Δ |
|---|---:|---:|---:|
| gate_up iq2 (36 calls) | 517.7 | 435.0 | −15.98 % |
| down iq2 (36 calls) | 250.2 | 213.9 | −14.51 % |
| gate_up iq3 (4 calls) | 43.7 | 34.3 | −21.51 % |
| down iq3 (4 calls) | 21.6 | 16.9 | −21.76 % |
| **family / chunk** | **833.1** | **700.1** | **−15.96 %** |

**Unprofiled 130k + 22k `:8020` A/B** (`bash ~/m146/ab145.sh TAG ab 4`, daily config, fresh serve
per arm, 22 081-token then 130 064-token prompt, max_tokens 4, greedy, thinking off):

| arm (fresh process) | 22k prompt_ms | 130k prompt_ms | 22k md5 | 130k md5 |
|---|---:|---:|---|---|
| `Q128W=0` off (batch 1) | 12 776.2 *(cold first process)* | 65 348.6 | `757acf6a…1d` | `b4892c85…73` |
| `Q128W=1` on (batch 1) | 10 372.6 | 62 490.1 | `757acf6a…1d` | `cc6c3a48…63` |
| `Q128W=1` on (batch 2) | 10 356.9 | 62 498.4 | `b4892c85…73` | `cc6c3a48…63` |
| `Q128W=0` off (batch 2) | 10 928.2 | 65 562.3 | `b4892c85…73` | `cc6c3a48…63` |

Paired: 130k **−4.67 %** (batch 2) / −4.37 % (batch 1); 22k **−5.22 %** (batch 2; batch 1 off is a
cold first-process outlier, on arm stable 10 373/10 357). **Determinism:** spec-ON greedy content
md5 varies per fresh boot (established 132/135/138/145 — here off arm itself gave `b4892c85…` vs
`cc6c3a48…` at 130k across two identical-env boots, and both arms flipped `757acf6a…` ↔ `b4892c85…`
together at 22k between batches). Batch 2 pairs matched both md5s; batch 1 matched 22k only. So
md5 is a boot-state signal, not a bitdiff test; the exactness evidence is kbench values (below)
and the unchanged q128 arithmetic (int32 MMA exact; same float fma chain order per block).

## 5. Kbench / exactness

`rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture <rkb> --all-rows`
(script `~/m142/kb142.sh` run unchanged on the 146 build; `.metal` sha256 `375cc4ed…ef97`):

| fixture / op | checked / passed | worst rel_l2 | note |
|---|---:|---:|---|
| rows_ggml | 22/22 | 1.824e-6 | |
| rec78 | 40/40 | 4.418e-5 | 40 capped |
| rec91c_attn_m3 | 56/56 | 1.404e-4 | 4 vacuous, 180 capped |
| rec91c_attn | 144/144 | 4.236e-4 | 4 vacuous |
| rec74 (all rows) | 29/30 | 9.284e-8 | pre-existing `mhc_mix hc=8` exact fail, same with `Q128W=0` and `Q128=0` |
| rec74 `--op index` | 10/10 | 0.0 | exact |
| **rec93b_prefill** | **16/16** | **1.886e-2** | moe tolerance 3e-2; same value as slice-137 q128 |
| **rec97_nax_i8** | **4/4** | **1.886e-2** | same |
| rec113_dec256 | 8/8 | 1.652e-5 | |
| rec116_slots | 8/8 | 7.785e-5 | |
| rec121_attn_dec | 8/8 | 5.307e-5 | |
| rec140_attn_dec | 12/12 | 5.307e-5 | 2 vacuous |
| rec141_fuse | 14/14 | 1.952e-4 | |

rec93b_prefill/rec97_nax_i8 are the fixtures that run the i8 MoE prefill row; no new `.rkb` was
added (same op row as q128, values unchanged at 1.886e-2). `rec74 --all-rows` failure is
pre-existing and independent of the MoE path.

## 6. Skipped / risks / next

- **Skipped:** standalone `tools/bench146.mm` bitdiff harness (the committed `.metal` + engine
  per-op profile row is the real-shape evidence; a w-chunk bitdiff vs q128 would prove the
  expected identical-code arithmetic); dedicated new `.rkb` fixture; quiet battery content md5
  (profile A/B rows, as 131–137); 16-row tail-band loads still on q128 via env default only.
- **Risk:** `Q128W=1` family gain −16.0 % hits the ≥15 % bar with ~1 % margin; stretch −25 %
  missed. `N%64 != 0` / `K%128 != 0` shapes and decode band (`T < 16*ne`) are untouched (env
  rollback `RADIANCE_MOE_Q128W=0` is one switch). `y_ld % 4 != 0` uses scalar stores. Panel
  buffer `2×64×144 = 18 432 B` + scales inside the old kernel's ~17 KiB threadgroup footprint.
- **Files:** `libr4d/r4d_ds41_ggml_i8.metal`, `libr4d/r4d_ds41_ggml_metal.mm`, `tasks/146-prefill-moe.md`,
  `docs/reports/146-prefill-moe.md`, `MEMORY.md`. Evidence host `~/.hermes/cache/scratch/m146/`
  (`prof_base.log`, `prof_q128w.log`, `build.log`, `gate.log`, parse script).
- **Gate:** code commit `1a22c182` gate **`61ed0ccee8819a3a` PASS** (`radiance-mac`, 674.5 s:
  build-host 197 tests / 2 skipped, build-mac 4.97 s, smoke-mac `radiance-on-mac-ok`; evidence
  `/home/don/llms/research/harbor/.harbor/evidence/2026-12-27T06-42-40-308Z-radiance-mac-61ed0ccee8819a3a.json`).
- Mac state left: shared tree `~/ai/src/radiance-mac` synced and built with the branch
  (`libr4d.so` 00:20 UTC; `strings` has `gg_nax_moe_dev_iq2_q128w`); `:8020` dead; `:8000` daily
  restored once from `~/ai/src/radiance-mac-daily` and smoked (`back online.`); no `-f` push, no
  merge; lease `mac_free_146` touched.
