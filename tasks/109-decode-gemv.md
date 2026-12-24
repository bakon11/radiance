# 109 — decode GEMV on the tensor path (slice B)

**Status:** ready
**Size:** L · **Base:** `mac/metal` @ `6298323f` · **Branch:** `night/109-decode-gemv` · **Mac is free now.**

**Deadline: report + push by 03:30 CST** (Bakon wants the Mac daily cut by 06:00 CST —
leave 04:00–05:30 for the dress rehearsal and switch). Time-box hard: one kernel, one band.

## What

Decode lever #1 from `docs/plans/decode-parity.md` (slice B) and `docs/research/decode-research-107.md`:
the decode step's top kernel rows run thread-level FMA at M=1..6. Put the **decode GEMV on the
tensor path** for the decode band only.

Budget (91c/95/96, per verify step): `moe_gemm_ggml` 19.9 ms / 80 calls (27 %), `gemm_nt_ggml`
7.9–9.2 / 562 (11–12 %), `logits_gemm_ggml` 2.9 / 2, `moe_gemm_q` 1.98 / 6. Decode 74.6 ms/step
(2.91 tok/step, doc 38.1 tok/s).

## The 107 rules (use them — they are why this can be bit-exact)

- **omlx `decode_nax.py`** (jundot/omlx, `omlx/patches/deepseek_v41/decode_nax.py`): NAX `matmul2d`
  16×32×16, `MAX_ROWS=16`, **K split chosen by shape only** → bit-identical NB=1 and verify
  (their #6775: M=4 +5.6 %, M=8–16 +12–22 %).
- **TensorFold PR #11198** row-count-independent verify: fixed split across rows 1..16, per-element
  scale in the 32-FMA chain, `pk.x` before `pk.y`.
- MLX 0.32.5 `qmv_mma`/`qmv_nax` 3–16 rows.
- Caution: omlx #6865 — a 4–16-row tensor verify can lose bit-exactness unless exact rows are
  armed; keep the dispatch gate static and conservative.

## How

1. **Bench first** (Mac scratch, row bench like `~/m96/mb.mm` / `~/m93/test_attn_nax.mm`): the
   `moe_gemm_ggml` iq2/iq3 gate_up + down shapes at M=1, 2, 4, 6 and the dense `gemm_nt_ggml` shape;
   ms + bitdiff vs today's kernel. Drop any shape that does not win.
2. New **`libr4d/r4d_ds41_ggml_dec.metal`** (97 precedent: own module, `CMakeLists.txt`), dispatched
   for the decode band only — **never** catch the T=36 verify or T=78 prefill tiles (98: 26.9 % decode
   regression when the verify fell into the M=64 tile).
3. If MoE wins, do it; then dense `gemm_nt_ggml` / `logits_gemm_ggml` if time allows. A partial
   (one family landed, rest listed) is a valid slice.
4. kbench: `rows_ggml` 22/22 + a fixture row for any new kernel name (`data/kbench_rows/`).
5. Paired quiet battery vs the `mac/metal` base in the same window (TF may be stopped for both rows —
   restore after; `qpre=qmid=qpost=maxq=0`, `:8020` killed); record per-row tok/s + hashes.
6. Report `docs/reports/109-decode-gemv.md` + Result + one `MEMORY.md` line; gate final commit;
   push fork `night/109-decode-gemv`. **No merge.**

## Acceptance (floors)

- A decode-band tensor GEMV row that is **bit-exact (bitdiff 0) or a stated deterministic
  re-baseline**, gated to M≤6 only; row bench + kbench in the report; gate PASS on the final
  commit; paired quiet battery numbers (or a plain statement if it is parity-only); no prefill
  regression.
- **Stretch:** doc decode ≥ 44 tok/s (+6), code ≥ 56.

## Constraints

- Time-box 03:30 CST; `:8020` only, killed after each batch; AMD `:8010` untouched; TF stop/restore
  handle in `docs/reports/104-doc-drift.md`; ccache gate env as 103 (`CCACHE_BASEDIR=$PWD
  CCACHE_NOHASHDIR=1`; 4 `__FILE__` objects rebuilt `CCACHE_DISABLE=1`); codeberg 504s — retry push.


## Result

**Landed** `libr4d/r4d_ds41_ggml_dec.metal` (own MTLLibrary) `gg_dec_moe_iq2_bf16` /
`gg_dec_moe_iq3_bf16`: expert-block (BM=8) x 128 col Metal 4 `matmul2d` 8x128x32 strict f32
(row stride 33), weights decoded once per expert block. **Bit-exact bitdiff 0** on every bench
shape (27k–614k outputs). Row bench: DS41 sparse band (M=1,2,4,6 / T=6..36 / ne=384) tensor is
0.51–0.56x (8-row tile padding) -> **not used**; dense band (T>=4*ne, avg >=4 rows/expert)
**1.32–1.33x** faster and bit-exact. Gate in `gg_moe_m`: `mt>=0 && T<=6*top_k && T>=4*ne`
(M<=6 tokens, dense band only); new Metal-only row `moe_gemm_ggml_dec256`. kbench rows_ggml
22/22, rec97 4/4, rec93b 16/16 (no rec109 fixture: `--record-rows` rejects native-block MoE
cases; open item). Paired quiet battery (TF frozen 91151, q 0/0/0/0, :8020 killed): six contents
byte-identical; doc decode 39.21 vs 39.21 tok/s (base b1 held 325.6 GiB vs slice s1 171.6 GiB,
memory states differ; prefill 2509 vs 2830 ms). Parity-only on DS41; +6 tok/s stretch not met.
Report `docs/reports/109-decode-gemv.md`; gate **4089be1bce79128f** PASS on `3c5074d3`; branch `night/109-decode-gemv`; no merge.
