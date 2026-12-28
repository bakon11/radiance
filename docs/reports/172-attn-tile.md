# 172 — decode attention tile: `ds41_attn_sparse_sink_fold` map + one lever (NO-CHANGE)

**Branch:** `night/172-attn-tile` · **Base:** `main` @ `de8d22ab` · **Code change:** none (NO-CHANGE with the map)
**Rollback:** n/a (no kernel / host change landed).

## Result

**NO-CHANGE with the map; bar not attempted in-engine because no change was kept.**
The decode attention is **not** a bad tile/grid.y split and the fold is already fused and free; the
41.6 µs/call (1.79 ms/step, 43 calls = 40 trunk M=4 splits=16 + 3 drafter M=5 splits=12, ~8.2
TFLOPS) is **8x8x8 `simdgroup_matrix` issue throughput** (~22 µs, 37 %), **key read + lf8 decode**
(~12 µs, 20 %), **parts merge read + fold** (~15 µs, 25 %, coherent-read bandwidth) and
**softmax/barriers/setup/part store** (~11 µs, 18 %). `splits=16` is already the wave-optimal split
for 80 M5 cores at M=4 (sweep below); a wider MMA tile is a `matmul2d` decode kernel rewrite, not a
tweak (16x16/16x8 simdgroup matrices are not in MSL — static_assert 8x8).

## Map (isolated kernel bench, `~/m172/bench172.mm`, Apple M5 Ultra)

`ds_attn_dec_sgmm` from the tree's `libr4d/r4d_ds41_attn.metal` verbatim, M=4 H=64 D=512 win=128
topk=512 ratio=2 lf8 NE=22528, o_rot=64 (fold on), grid (M·H/8, splits), 128 thr; 20-dispatch
medians with a buffer barrier between dispatches (a fused dispatch resets its own counters):

| arm (fused of1, ms) | s8 | s12 | **s16** | s20 | s24 |
|---|---:|---:|---:|---:|---:|
| fused + fold | 0.1276 | 0.0633 | **0.0585** | 0.0615 | 0.0807 |
| fused, fold off | 0.0728 | 0.0600 | **0.0584** | 0.0591 | 0.0799 |
| kernel only (fuse=0, parts no merge) | 0.0636 | 0.0502 | **0.0454** | 0.0442 | 0.0614 |

s8/s16/s24 wave quantisation on 80 cores (256/512/768 TGs = 3.2/6.4/9.6 waves) explains the sweep;
s20 has the fastest kernel-only (640 TGs = 8 exact waves, 4 key blocks) but its larger parts
traffic makes the fused time worse. **Grid.y split is not over-split at M=1..4** (premise checked).

Ablations at s16, fused of1 (ms, delta vs full 0.0593):

| ablation (source substitution) | ms | delta / reading |
|---|---:|---|
| full | 0.0593 | — |
| `nokey` (`ds_sgmm_key8` → 0) | 0.0472 | **−12.1 µs**: key global read + lf8 e4 decode |
| `nopart` (skip parts store) | 0.0586 | −0.7 µs: coherent part write is near free |
| `nomerge` (fuse off in kernel) | 0.0444 | **−14.9 µs**: merge read (16 splits × 514 f32/head, 8.4 MB/call) + fold |
| `nomma` (MMA → no-op) | 0.0375 | **−21.8 µs**: QK+PV 8x8 MMAs (+ PV shared loads/bf16 cvts) |
| fold off (`o_rot=0`) vs on | 0.0584 vs 0.0585 | **fold ≈ 0**: already fused into the merge, not a lever |
| `noexp` | unreliable (exp identity breaks numerics) | omitted |

Reading: kernel-only 45.4 = 21.8 MMA + 12.1 key + ~11.5 softmax/barriers/setup; merge+fold adds
14.9 → 59 µs isolated (in-engine 41.6 µs/call is lower: real keys are warmer/less random than the
NE=22528 bench). 0.34 GFLOP / 41.6 µs = 8.2 TFLOPS. MSL only offers 8x8 `simdgroup_matrix`
(16x16 / 16x8 rejected by the compiler's `static_assert(Cols == 8 && Rows == 8)`), and 160 8x8
MMAs/sg over 5 key blocks at ~5–6 ns issue = the 22 µs MMA band. Parts: 8.4 MB write + 8.4 MB
coherent read (f32, 514/head/split) → 14.9 µs ≈ 560–600 GB/s coherent-read ceiling.

## Lever candidates (why none landed)

- **Wider tile / more heads per TG**: 16 heads/TG halves key read (12→6 µs) and TG setup
  (5.5→2.8 µs), but halves groups (16 at M=4): with splits=16 that is 256 TGs = 4 waves vs 7, and
  the 2x MMA per TG makes MMA 22→25 µs — projected ~10 % only (wave quantisation eats it). 16x8 /
  16x16 simdgroup matrices do not exist in MSL.
- **matmul2d 16x32x32 tile** (the real 6–8x MMA lever, 164's prefill tile): the existing prefill
  `ds_attn_sparse_sink_nax_lf8_ws` at M=4 runs in **118 µs** kernel-only (16 TGs, no split-K,
  `~/m172/bench172nax.mm` + `nax_m4.log`; widen would add ~0.2–0.36 ms for 22528 cols). A split-K
  matmul2d decode tile + parts/merge/fold is a new kernel (template surgery in `nax_impl` to store
  the DS_SGMM parts layout), estimated 2–3x on the MMA band → target ~0.8–1.0 ms/step, **next slice**.
- **Reduce parts traffic** (bf16/f16 parts or fewer splits) changes math and only ~12 % at f16.
- **Fuse the fold**: already fused (slice 141); fold costs ~0 in the bench.
- **Grid.y split**: s16 is already the optimum; s20 kernel-only is 1.2 µs faster but fused is 3 µs
  slower.

## Verification / state

- No code, MSL, math or engine change (`git diff de8d22ab` = tasks/report/MEMORY only) → md5s,
  kbench floors and rec fixtures untouched; **no rec172 fixture** needed.
- Engine base row (unchanged binary from 171, quiet `:8020`, doc 2346 tok greedy 120 × 3 fresh,
  cache 0, `~/m171/out_ab3`): step 45.0 ms, 59.95 tok/s, tok/step 2.67/2.73/2.67, md5
  `92257d74`/`53010bc8`/`93ae9b85`; family `attn_sparse_sink_fold` 1.79 ms/step (167/171 profile).
- Mac: `:8020` not booted this slice; daily `:8000` stopped at the end (left DOWN); `:8010`
  untouched. Artifacts `~/m172/` (`bench172.mm`, `bench172`, `r4d_ds41_attn.metal`, `map_m4*.log`,
  `abl*_m4.log`, `bench172nax.mm`, `bench172nax`, `nax_m4.log`, `micro16.mm`).
- Gate: **b5779103f10f7b1d PASS** (`build-host` after the known ccache `__FILE__` trap objects rebuilt with `CCACHE_DISABLE=1`, `build-mac` 5.1 s, `smoke-mac` radiance-on-mac-ok, 27.8 s).
