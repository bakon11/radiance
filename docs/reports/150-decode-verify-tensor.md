# 150 — decode: narrow-B tensor GEMM for the verify band (M=4)

Branch `night/150-decode-verify-tensor` (rebased clean onto `mac/metal` `b91389ab`; no merge).
**Result: MISS** — bench showed the narrow-B Metal 4 tensor GEMM path is *slower* than the
existing M=4 kernels on every dense row at M=4 on this M5 Ultra, so the gate is landed **closed**
(`RADIANCE_GG_NARROW=1` opt-in probe only; default = old bit-identical path). Family cut 0 %
(bar −20 %), step 0 % (bar ≥5 %), no regression (default path untouched).

## What landed

- `libr4d/r4d_ds41_ggml_dec.metal` — `gg_nb_q{8,5,6}_bf16`: Metal 4 `matmul2d` 8×32×32 (SG=4,
  128 threads) narrow-B verify kernel. One threadgroup = 32 weight rows × 8 token columns
  (tokens padded to 8), K chunk = one 256-K weight block (8 units). Lanes `uin=tid&7` cover
  the 8 units of one block for the same row, so 8 lanes share a block's cache lines
  (block-coalesced, same idea as `gg_warr`'s lane-per-unit, with the tensor pipe doing the
  M-row FMAs). Each lane decodes its unit into slab-major half A (8×32×32); 8 token rows stage
  x at the matching `goff(u,G)` K order; 8 `matmul2d` calls accumulate fp32 `cT`.
- `libr4d/r4d_ds41_ggml_metal.mm` — 3 pipelines (`gg_nb_q8/q5/q6_bf16`, not part of
  `g_init_ok` so old devices keep init), dispatch in `gg_gemm_m` after the M=6 q8 gate, before
  `gg_warr`, gated `M == 4 && ty 0..2 && !logits && K <= 8192 && K % 256 == 0`.
  Env knob **`RADIANCE_GG_NARROW=1`**; absent/0 → old path (default).
- `tools/bench150.mm` — committed row bench (real daily shapes × M 1..6, old production kernel
  vs `gg_nb`; prints old/new ms, ratio, bitdiff, rel_l2, determinism).

Build/run (Mac, from repo root):

    clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
      tools/bench150.mm -o /tmp/bench150
    /tmp/bench150 libr4d/r4d_ds41_ggml_dec.metal libr4d/r4d_ds41_ggml.metal

## Row bench150 (M5 Ultra, 2026-12-27, M=4 acceptance rows)

Real dense verify shapes at M=4 (the 6 shapes that actually reach `gg_nb` under the gate;
q_b 32768×1280 is col-band + rope-folded, q_a/kv_g/o_a are wave/8-group ops, shared q6
gate_up is `gemm_nt_ggml_gated`):

| shape | ty | old ms | new ms | old/new | bitdiff | rel_l2 |
|---|---:|---:|---:|---:|---:|---:|
| `5120x8192` o_b | q6_K | 0.0644 | 0.1259 | 0.51× | 1549 | 7.09e-04 |
| `5120x8192` o_b | q5_K | 0.0659 | 0.1278 | 0.52× | 11 | 5.08e-05 |
| `5120x2304` shared down | q6_K | 0.0328 | 0.0431 | 0.76× | 1565 | 7.55e-04 |
| `5120x2304` shared down | q8_0 | 0.0321 | 0.0514 | 0.62× | 0 | 0 |
| `4608x5120` shared q8 gate_up | q8_0 | 0.0437 | 0.0978 | 0.45× | 0 | 0 |
| `25600x6144` engram_kv | q6_K | 0.2188 | 0.3152 | 0.69× | 8063 | 7.22e-04 |
| **sum** | | **0.4577** | **0.7612** | **0.60×** | | **cut −66.3 %** |

All slower than the production old kernel at M=4 (`gg_warr_m4`; q8 M=6 `mma_q8` rows also
lose/time; see bench output for M=1..6: M1 0.42×, M2 0.25×, M3 0.31×, M4 0.60×, M5 0.41×,
M6 0.45×). Determinism `det=0` (two runs bit-identical) on every row. q8_0 is bit-identical
to `gg_warr` (exact int8 codes in bf16); q5_K nearly exact (11 outputs, 5e-5); q6_K drifts
(half staging: 7.1e-4 rel_l2, ~30 % of outputs 1 ulp).

Why it loses: at M=4 the 8-token tile wastes half the tensor work, and the q6/q5 decode ALU
(≈8–12 ops/value) is unchanged from `gg_warr`'s lane-per-unit staging, while `gg_warr_m4` on
M5 Ultra already runs at ~530 GB/s effective (near its block-coalesced limit); the MPP
`matmul2d` run/barrier overhead plus half-staging stores make the tensor path 0.45–0.76× old.
A second probe (q6_K on the existing `gg_mmawk8_q8_bf16` simdgroup 8×8×8 shape, 8 rows/TG,
8 warps split-K) was also slower (0.078 ms vs 0.064 ms, 0.82×) and was not wired. This is the
opposite of the prefill/large-M result (llama.cpp #35281 / our 132 NAX M=6-only win).

## Gate / default path

Because every M=4 row is slower, the dispatch gate is landed **closed**:
`RADIANCE_GG_NARROW=1` turns it on, default (unset) keeps `gg_warr_m4`/`gg_warr_row`
bit-identical to tip. Therefore:
- `gemm_nt_ggml` family at M=4: 0 % cut (acceptance bar −20 %, stretch −30 %): **miss**.
- step spec-ON: 0 % (bar ≥5 %): **miss**.
- spec-OFF / 22k: default path byte-identical (no numeric change at all) → no regression.
- kbench floors: all fixtures validate the unchanged default path; `rows_ggml` etc. unchanged.
  New fixture: not separately recorded (new kernel is opt-in only; a `--record-rows` fixture
  with default env would not invoke it) → **fixture item missed**; worst rel_l2 of the probe
  kernel recorded above (q6 7.55e-04, q5 5.08e-05, q8 0).
- 22k spec-OFF md5 / short-answer content: identical to tip (old kernels bit-untouched) —
  no association drift imposed.

## Notes / next lever

- `execution_simdgroups<4>` with 8×32×32 compiled/runs (legal), so the MPP dims are not the
  blocker; it's the tensor efficiency at 4 live tokens + scalar decode ALU. A future win needs
  either a narrower token tile (not <8 in MPP) or a cheaper K-side decode (KS=64 SWAR) that
  `gg_warr` itself can use at M=1..6, or pushing the tensor path to the 5–6 row band where
  8-token waste shrinks.
- Task file Result updated; MEMORY.md one line added.
