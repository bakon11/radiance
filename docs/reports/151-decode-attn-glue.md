# 151 — decode attention SGMM f32x2 split-part I/O (+ glue-chain survey)

**Branch:** `night/151-decode-attn-glue` (rebased onto `mac/metal` @ `3de70453` clean, no conflict)
**Verdict: bar missed.** Row bench cuts the decode attention kernel **3.1–3.4 %** (M=1 / M=4,
fused `o_f`), bit-exact; that is ~0.06–0.08 ms of a ~50 ms step (~0.1–0.2 %), far under the ≥8 %
step bar. Lever is safe, bit-exact, default on and env-rollbackable; ship behind a follow-up if
the attention family is revisited with a structural change.

## Profile at tip (host work first)

Quiet host tip profile `prof151_tip.log` (`:8020`, spec ON, doc prompt, `profile-ops: true`,
`RADIANCE_PROFILE_EVERY=1`): steady decode table deltas (~25–34 ms family sum) put
`attn_sparse_sink_fold` at **2.0–2.75 ms/step / 42–43 calls** (≈0.047–0.064 ms/call, matching the
row bench). Classic glue families from RC1 (`swiglu_clamped`, `rope_rows_roundtrip`,
`ds41_rope_rows`, `rmsnorm_rope_roundtrip`) show ~0 delta at this tip — already folded by
138/141/149, so the "top-5 glue chain" alternative is not available anymore; the remaining
non-MoE/non-mhc heat is attention SGMM, `gemm_nt_ggml_rope` ~2.0 ms and dense `gemm_nt_ggml`.
MoE (`moe_gemm_ggml*` ~9–13 ms) and `mhc_post_collapse_rmsnorm_fold` ~4.7 ms dominate but are
outside the accepted family.

## Lever

`libr4d/r4d_ds41_attn.metal` + `libr4d/r4d_ds41_attn_metal.mm` (one commit `2ed6e046`):
- decode SGMM split parts were written/read as 32-bit scalar coherent stores/loads per element
  in both the fused-merge body and the standalone merge kernel; this change packs adjacent
  `(acc_k[0], acc_k[1])` / `(m, l)` pairs as **`float2` coherent stores and loads** (16 stores
  per thread instead of 32, 2 loads instead of 4 per split in merge; layout and arithmetic
  unchanged, so bits identical).
- Rollback/A-B knob **`RADIANCE_ATTN_DEC_VEC=0`** restores scalar part stores (block branch once
  per store block; reads remain `float2` over the same floats — bit-identical either way).
  Default on. Existing `RADIANCE_ATTN_DEC_SPLIT=0` remains the split-policy knob.

## Row bench (committed `.metal` template, Mac `~/m151/bench151`)

`bench151.mm` loads the repo `.metal` from `git show HEAD^:libr4d/r4d_ds41_attn.metal` (base)
and the committed tip file, 15-buffer `ds_attn_dec_sgmm` fused launch, same-process alternating
old/new (median of 5 × 20 dispatches, `RADIANCE_ATTN_DEC_VEC=1`), random q/wc/acc/cs inputs,
M5U Mac. `of=1` is the trunk `o_f` epilogue path (the shipped one); `BITDIFF2` = all
`M*H*D` output bf16 elements after the timed runs (0 = bit-identical).

| geometry | old ms | new (vec=1) | ratio | vec=0 | bitdiff |
|---|---:|---:|---:|---:|---:|
| M=4 splits=16 of=1 | 0.0617 | **0.0596** | **0.966** | 0.0617 | 0 / 131072 |
| M=1 splits=16 of=1 | 0.0542 | **0.0525** | **0.969** | — | 0 / 65536 |
| M=4 splits=16 of=0 | 0.0598 | 0.0606 (vec-outer run) | ~1.01 noise | — | 0 / 131072 |

Earlier scratch ablations (same bench, not landed): removing key loads `0.819×` fused; removing
part stores `0.947×` fused; bf16 parts slower + not exact; `e4` constant/table copy neutral;
merge exp broadcast ~0.981× (dropped to keep the diff one lever). Ablations say the remaining
attention cost is split bookkeeping/key decode + merge tail; a structural lever (share key
sweeps across the verify rows or a 16-head tile) is needed for an ≥8 % step cut.

## Quiet `:8020` A/B (spec ON, doc prompt max_tokens 4, profile-ops)

Daily `:8000` stopped first (it was down at start, kept down; restored once at end, fact 2035).
Same binary, one fresh serve per arm, `RADIANCE_ATTN_DEC_VEC=0` vs default:
`~/m151/ab/VEC0.log`, `~/m151/ab/VEC1.log`.

| arm | predicted_n | predicted_ms | prompt_ms | attn total ms (first table) | attn delta/step |
|---|---:|---:|---:|---:|---:|
| VEC0 (`=0`) | 4 | 158.79 | 2062.45 | 2.282 (46 calls) | 4.12 / 3.98 (profile-perturbed) |
| VEC1 (default) | 4 | 159.78 | 2137.76 | **2.047** (46 calls) | 1.53 / 2.78 (profile-perturbed) |

Spec-ON content varies per boot by design (140/149): VEC0 `- Allowed as`, VEC1
`- **Core configuration`; spec-ON content md5 not a determinism claim. `profile-ops` perturbs
step timing heavily (141), so the 0.235 ms first-table attention gap is directionally right but
not a resolved step A/B; unprofiled predicted_ms 158.8 vs 159.8 is noise on a 40 ms step.
**22k spec-OFF deterministic md5 was not run** (host deadline); bit-exactness rests on
row-bench bitdiff 0 and kbench rec140/rec121 12/12, 8/8 worst `5.307e-05`.

## kbench (Mac shared tree, committed tip build)

`build/bin/rad-kbench --home build/radiance_home --fixture data/kbench_rows/<f>.rkb --all-rows`:
rec140_attn_dec **12/12** rel_l2 5.307e-05 (fixture, new gate path), rec121_attn_dec 8/8
5.307e-05, rec78 40/40 4.418e-05 (40 capped), rec93b_prefill 16/16 1.886e-02, rec97_nax_i8
4/4 1.886e-02, rec113_dec256 8/8 1.652e-05, rec116_slots 8/8 7.785e-05, rec122_glue 64/64
6.821e-04, rec138_fuse 14/14 6.758e-05, rec138_pcn_hc3 4/4 7.796e-08, rec141_fuse 14/14
1.952e-04, rec145_index_gather 80/80 0.0. No new kernel name → no new fixture; rec140/121 are
the decode-attn fixtures and pass unchanged (no regression). `rows_ggml`/`rec91c_attn*`/`rec74`
fixture files are not in the Mac shared tree's `data/kbench_rows/*.rkb` list; not rerun here.

## Mac state / handoff

- Mac build: `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh` rc 0 (07:00,
  `libr4d.so` 1661512 B fresh; exe kept old mtime since only libr4d changed — host
  `args.vec` + Metal change; `strings libr4d.so | grep -c RADIANCE_ATTN_DEC_VEC`=1).
- `:8020` dead after both arms; `:8000` restored once from `~/ai/src/radiance-mac-daily`
  (`RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash
  scripts/mac/serve-mac-daily.sh 8000`), `/v1/models` 200, smoke `back online.`
- Lease `mac_free_151` touched when complete. No merge; fork `night/151-decode-attn-glue`
  pushed without `-f`, `ls-remote == rev-parse` verified.
- **Bar missed:** row bench attention −3.4% vs target attention ≥~35% (for ≥8 % subtotal) /
  stretch; step Δ within noise. Follow-up should target a structural attention reduction
  (key-sweep sharing across verify rows or 16-head tile), not another part-I/O micro-opt.
