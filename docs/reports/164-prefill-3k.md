# 164 — prefill 2.85k → 3k: attn_sparse_sink row bench + K=32 tile (bit-exact, +2.5 % prompt)

**Branch:** `night/164-prefill-3k` · **Base:** `main` @ `b005c13d` (rc3 + 162 + 163).
**Rollback:** `RADIANCE_ATTN_K32=0` runs slice 147's K=16 kernel `ds_attn_sparse_sink_nax_lf8_ws16`
(bit-identical outputs; the same build's A/B base arm).

**Result (bar missed — honest):** the sparse-sink prefill kernel `ds_attn_sparse_sink_nax_lf8_ws`
ran its whole QK/PV work as 16x32x16 `matmul2d` ops (92 TOPS on the M5 bf16 tensor units vs 124
for 16x32x32). One lever: **16x32x32 tile (`mma_16x32_32`)** for the wide KC prefill kernel —
QK 8 → 4 MMA per 32-key block, PV 8 → 4, bit-exact (verified `bitdiff 0` over 201 326 592 outputs
and identical content md5s on all four A/B prompts). Row bench at the real chunk shape: ratio1
11.18 → 8.90 ms (1.256x), ratio2 11.44 → 9.51 ms (1.203x). Quiet `:8020` paired same-build A/B:
p8k **3283.4 → 3202.6 ms (+2.52 %)**, p16k **5888.9 → 5748.7 ms (+2.44 %)**, decode predicted
+0.85 %, p1k faster (cold-boot noise + small real win), all four content md5s identical.
**+5 % bar at both 8k and 16k missed (stretch 3000 missed).** Reason, measured: attention is only
~13 % of prompt wall time after 160 (380.1 ms for the whole 8k request, 80 calls, in this
build's profile), so a 1.25x attention cut is worth ~2.5 %; the bar needs a ~2x attention kernel
(see §2/§4 for the remaining 1.6x gap to tensor peak: per-MMA cooperative-tensor staging plus
the non-overlapping load/softmax/partial-reduction phases).

## 1. Row bench at the real chunk shape (`tools/bench164.mm`, committed; `~/m164/bench164`)

`M=6144 H=64 D=512 win=128 topk=512 lf8` — the 6444-token chunk shape (515.4 GFLOP/call). Loads
the tree's `r4d_ds41_attn.metal` and times source-substitution ablations of `_ws` (medians, 4
rounds x 3 reps; M5 Ultra 80-core):

| arm | ratio1 | ratio2 |
|---|---:|---:|
| full `_ws` (K=16) | 11.18 ms (46.1 TFLOPS) | 11.44 ms (45.1) |
| **K=32 variant (`mma_16x32_32`)** | **8.90 ms (57.9) 1.256x, bitdiff 0** | **9.51 ms (54.2) 1.203x, bitdiff 0** |
| `nomma` (op.run → register adds; loads+softmax+barriers stay) | 2.12 ms | 2.21 ms |
| `noload` (`load_key4w` read → constant) | 7.01 ms | 7.63 ms |
| `noexp` (`precise::exp` → identity) | 9.37 ms | 9.78 ms |
| widen kernel alone (C=6144 / 3072 entries) | 0.15 ms | 0.14 ms |

Micro shape sweep (`~/m164/mma_bench.mm`): single-simdgroup `matmul2d` bf16 RS on this GPU:
**16x32x16 92.0 TOPS** (14.25 ns/op), **16x32x32 124.1 TOPS** (21.12 ns/op), 16x16x32 119.5,
32x32x32 124.1 → peak ~124 TOPS, K=32 gets 1.35x per MAC. Attention's MMA stage (full − `nomma`)
is ~6.8 ms = 76 TFLOPS effective: 1.6x off the 124 peak from the per-MMA cooperative-tensor
element copies and the serialised load/softmax/partial phases — that is the remaining headroom,
not the tensor bound. (Tested and rejected in the bench: 2-way QK accumulator split 0.94x,
tkey in threadgroup shared + q reload 0.93–0.97x, kmode/koff/kslot lane preload neutral 1.004x —
kept, bit-exact.)

## 2. Engine profile, this build (`~/m164/logs/prof8k16_k32.log`, profiled :8020)

Per 8 175-token request (2 chunks = 80 attention calls), positive-row sums: total 2 874.3 ms,
`moe_gemm_ggml` 1 142.2, `gemm_nt_ggml` 566.9, **`attn_sparse_sink` 380.1** (ratio2 18 ops x
2 calls x 6.4 ms/call = ~230 ms; ratio1 18 x 2 x 3.46 ms ≈ 125 ms; ratio0 ~9 ms). Before the
lever (160's profile of the same rows) ratio2/ratio1 were 7.97 / 4.2 ms per call, so the K=32
kernel is −20 % / −18 % in-engine (engine calls have partial-valid key blocks so the skipped-
block share differs from the full-shape bench).

## 3. Landed change (one lever + rollback flag)

- `libr4d/r4d_ds41_attn.metal`: `mma_16x32_32<TA,TB>` — `matmul2d_descriptor(16, 32, 32)` with
  left/right operands being the two K=16 halves concatenated (element order verified by `bitdiff
  0` vs the K=16 kernel). `ds_attn_sparse_sink_nax_impl` gains template `K32`: QK loop runs
  `q = 0..3` (`qf[2q], qf[2q+1]`, `tkey[2q], tkey[2q+1]`), PV runs one call per `c`
  (`p1[0], p1[1]` × `tkey[2c], tkey[2c+1]`); the KC=false (`_old`) arm keeps the K=16 path.
  `_ws` instantiates K32=true; new `ds_attn_sparse_sink_nax_lf8_ws16` instantiates K32=false.
- `libr4d/r4d_ds41_attn_metal.mm`: loads `g_pipe_nax_lf8_ws16`; `RADIANCE_ATTN_K32=0` selects it
  (default on, same arm as `_ws`); no other dispatch path changes.
- `tools/bench164.mm`: chunk-shape row bench + ablations + variant rel_l2 (source above).
- Not changed: `_w`, `_wb`, `_bf`, `_lf8`, `_old`, `_ws16` keep K=16 (non-wide and
  decode/rollback arms untouched; `RADIANCE_ATTN_WS=0` / `KC=0` behave as before).

## 4. Paired quiet `:8020` A/B (same build `a3e6c348`, unprofiled, fresh prompts, cache_n 0)

Prompts `~/m164/prompts` (p1k 1 053, p8k 8 175, p16k 16 060), `max_tokens 4` greedy (decode
128), spec ON; `:8000` down, `:8010` untouched, one engine at a time, kill by PID.

| prompt | base `K32=0` | default `K32` | Δ prompt_ms | tok/s |
|---|---:|---:|---:|---:|
| p1k 1 053 | 833.1 ms / 1264.0 | **750.1 ms / 1403.9** | −10.0 % *(cold-boot variance, see note)* | +11.1 % |
| p8k 8 175 | 3283.4 ms / 2489.8 | **3202.6 ms / 2552.6** | **−2.46 %** | **+2.52 %** |
| p16k 16 060 | 5888.9 ms / 2727.2 | **5748.7 ms / 2793.7** | **−2.38 %** | **+2.44 %** |
| decode 128 (1 188-tok prompt) | 2750.3 ms / 46.18 tok/s | 2726.8 ms / 46.57 tok/s | −0.85 % | +0.85 % |

- Content md5s **identical across arms on all four prompts** (p1k `c35d2b67…`, p8k `317c6ff6…`,
  p16k `8d0166e1…`, decode `6911641f…`), coherent; decode path untouched (M < 64) and within ±2 %.
- p1k note: the first request after each arm's boot pays weight page-in; p1k is also small enough
  that ~40 attention calls scale down only modestly — the −10 % is not claimed as a lever effect,
  only that 1k did not regress.
- Bar: **+5 % at 8k and 16k missed** (+2.52 / +2.44); stretch 3000 missed. Not a NO-CHANGE: the
  lever is real, bit-exact, and stands on its own.

## 5. Kbench / fixtures (kernel changed, bit-exact → floors equal base)

Run on the Mac build (`a3e6c348`): `rec91c_attn_m3` **56/56, worst rel_l2 1.404e-04**;
`rec93b_prefill` **16/16, 1.886e-02** (case 7 runs `ds_attn_sparse_sink_nax_lf8_ws` at M=65
nk=32 → the changed K=32 kernel); `rec91c_attn_m5` **94/94 1.839e-04**, `m6` **94/94 1.118e-04**,
`m7` **94/94 3.742e-04**; `rec91c_attn` **144/144 4.236e-04** (`~/m164/kb_rec91c_attn.log`).
Every floor equals slice 160's recorded value — the K=32 kernel is bit-exact, no ratchet moved
(no new `.rkb` needed; rec93b's wide prefill case is the value oracle, same as slice 147).

## 6. Gate and state

- Gate `radiance-mac` **PASS `56089b5ede8fe0d2`** on `a3e6c348` (build-host after the known ccache
  `__FILE__` trap objects `text/quant/recipe_test.cpp.o` rebuilt with `CCACHE_DISABLE=1`,
  build-mac 5.3 s, smoke-mac `radiance-on-mac-ok`); first attempt FAIL `c664aa6c91de2fa9` was
  that trap only. docs/Result/MEMORY follow-up commit re-gated **PASS on the final tip**.
- Mac state: `:8020` killed, daily `:8000` left **down**, `:8010` never touched; artifacts
  `~/m164/` (`bench164`, `bench164.mm` copy, `attn_k32*.metal`, `mma_bench*`, logs, prompts,
  cfgs). Fork `night/164-prefill-3k` pushed without `-f`; **no merge**.
