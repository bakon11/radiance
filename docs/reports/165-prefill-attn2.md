# 165c — 165b review reject closed: all seven arms re-run (persistent restored), honesty nits fixed; NO-CHANGE stands

**Branch:** `night/165c-persistent` · **Base:** `main` @ `c45b7e29` (rc4 + 167..174 + 165b).
**Rollback:** none — bench-only slice; no kernel change (`libr4d/*` untouched, metal md5 `4b1a31c9…`).

**Result (NO-CHANGE):** the missing `persistent` arm is restored in `tools/bench165.mm` and all seven
arms are re-run on the corrected inputs: **persistent is bit-exact (0 diffs) but slower** — 7.94 / 8.45 ms
vs full 7.63 / 8.11 ms = **0.961× / 0.960×** (old 9.27 / 9.96 ms came from the broken-kw run).
No bit-exact arm reaches the 1.2× row-bench bar; **NO-CHANGE stands** (bench-only, no `libr4d/*`
change). Honesty nits fixed: `kw_nz` is a measured comparison against the CPU-model expected count
(equal, `kw_bad_cpu=0`), the stale hard-coded `vs 164` column is dropped, the input check hashes the
whole `sel`/`pos`/`cu`/`sink` arrays, and the gate citations state both the code-commit and final-tip
evidence digests.

## 1. What changed in `tools/bench165.mm` (from 165b -> 165c)

1. **`persistent` arm restored** from slice 165's candidate (`~/m165/cand1.metal`, the variant behind
   the old 9.27/9.96 number, never in the bench table): the QK left operands (four Q slices) are held
   as cooperative tensors, the QK destination accumulates the four K=32 QK MMAs, and four PV
   destination cooperative tensors are the running accumulators across blocks instead of
   `frag<float> acc[4][2]` — same ops/order, claimed bit-exact. It is now the seventh source
   substitution arm and gets the same real bit-compare as the others.
2. **`kw_nz` criterion:** the bench now counts the CPU model's expected nonzero bytes in the same
   full-element loop as `kw_bad_cpu` and prints `kw_nz=<measured> (cpu_model=<expected>)`; the old
   implicit literal bar `6,291,456` (= `C*512*2`) is gone.
3. **Stale `vs 164` column dropped** (it hard-coded bench164's 8.90/9.51 ms baseline, measured with
   the same widen-binding bug as bench164; output now prints ms / TFLOPS / real bitdiff only).
4. **Whole-array input check:** FNV-1a 64-bit hashes of the full `sel` (`M*TOPK*4`), `pos` (`M*4`),
   `cu` (`(S+1)*4`) and `sink` (`H*4`) buffers are taken before each ratio's timing/compare loops and
   re-hashed after; the sampled values (`sel0`, `pos[M-1]`, `sink0`) are still printed for context.
5. **165b fixes retained:** widen dispatch binds `bs[4]`/`bs[5]`/`bs[11]` (cc/cbt/kw at 0/1/2); each
   non-full arm still re-runs the full kernel into `ob_ref` before comparing its fresh `obv`.

## 2. Corrected row bench (`~/m165c/bench165`, M=6144 H=64 D=512 nk=640, 515.4 GFLOP/call)

Tree `libr4d/r4d_ds41_attn.metal` verbatim (md5 `4b1a31c90fb779cd622acaebef869a8d`); arms are source
substitutions compiled per arm. Output saved `~/m165c/bench165.out`:

| arm | ratio1 (TFLOPS) | ratio2 (TFLOPS) | ×full r1 / r2 | bitdiff r1 / r2 (of 201,326,592) |
|---|---:|---:|---:|---:|
| full (164 K=32, reference) | 7.63 ms (67.5) | 8.11 ms (63.5) | 1.000 / 1.000 | 0 (ref) / 0 (ref) |
| nobar (all `threadgroup_barrier` removed — racy timing floor) | 7.37 ms (69.9) | 7.07 ms (72.9) | 1.035 / 1.147 | 48,731,022 / 54,843,978 |
| nopart (4-sg partial sum 4 shared loads → 1; timing ablation) | 7.07 ms (72.8) | 7.54 ms (68.4) | 1.079 / 1.076 | 16,214,887 / 17,419,484 |
| fast (K=32 keys branch-free when a block's 4 keys share a mode) | 7.57 ms (68.1) | 8.06 ms (64.0) | 1.008 / 1.006 | 0 / 0 |
| precomp (all-block descriptor table in shared, 128-thr fill + fast) | 8.07 ms (63.9) | 7.67 ms (67.2) | 0.945 / 1.057 | 0 / 0 |
| pp (ping-pong partial buffer + end-of-block barrier removed) | 8.84 ms (58.3) | 9.22 ms (55.9) | 0.863 / 0.880 | 0 / 0 |
| **persistent** (QK left + QK/PV destination cooperative tensors live across blocks) | **7.94 ms (64.9)** | **8.45 ms (61.0)** | **0.961 / 0.960** | **0 / 0** |

`nobar` diff count varies run to run (races: 48.7–54.8M observed); `nopart` is exactly
16,214,887 / 17,419,484 (matches the review's independent re-run and confirms the compare is
real); `fast`, `precomp`, `pp`, `persistent` are genuinely 0-diff vs the reloaded full arm.

**Checks (M=6144):** ratio1 `kw_nz=6,188,653 (cpu_model=6,188,653)`, `kw_bad_cpu=0` (every kw element
equals the CPU widen model; the 102,803 zero bytes are exactly those the model also predicts —
E4M3 zero codes / zero scale / bf16 zero low bytes); ratio2 `kw_nz=3,094,503 (cpu_model=3,094,503)`,
`kw_bad_cpu=0`. Whole-array input hashes identical before/after (`ok=1`), e.g. ratio1
`sel=d89e6cb7cc1fe0d3` both sides, `pos=68c6f9a0cc303d83`, `cu=8d49e57ed6ce473b`,
`sink=bb180be59c542896`; ratio2 `sel=47672a64ea9a5922`, others equal. `cu=0,6144`,
`sink0=4.4900`, `pos[M-1]=6143`, `sel0=0` (ratio1) / `-1` (ratio2).
M=256 sanity (`~/m165c/bench165_M256.out`): `kw_nz=257,949 (cpu_model=257,949)` ratio1 /
`128,920 (cpu_model=128,920)` ratio2, `kw_bad_cpu=0`, whole-array hashes equal (`ok=1`),
`persistent` bitdiff 0 both ratios.

**Why the "vs 164" numbers moved:** `tools/bench164.mm` has the **same widen binding bug** as 165's
old bench (`bench()` binds its widen pass with `bs[0..2]` = qb/wc/wbt, bench164.mm:220-223), so its
8.90 / 9.51 ms baseline was measured on the same degenerate zero-kw inputs. The `full` arm here is
164's exact kernel, so its 7.63 / 8.11 ms shows the old baseline was a broken-input harness artifact.
The hard-coded `vs 164` column is now dropped from the bench output; the only valid comparison on
this harness is arm vs full. The 1.2× bar's absolute thresholds rest on that stale baseline; on the
corrected harness no arm is 1.2× vs full.

## 3. Verdict (corrected, all seven arms)

- **persistent** (the review's open question): **bit-exact (0 diffs) but 0.961× / 0.960× vs full** —
  slower on both ratios (7.94 / 8.45 ms vs 7.63 / 8.11). Holding cooperative tensors live across
  blocks costs more than the fragment staging it removes; the old 9.27 / 9.96 ms (0.965× / 0.960×)
  was measured on the broken-kw inputs, and the corrected run keeps the same verdict, not ≥ 1.2×.
- **Barrier ablation is not the whole gap:** with every barrier removed (`nobar`, incorrect races),
  the kernel is only **7.37 / 7.07 ms vs 7.63 / 8.11 full = 1.035× / 1.147×**; most of the gap
  remains with zero synchronisation.
- **nopart** (not bit-exact, ~16–17M diffs) is 1.079× / 1.076× — the partial-sum shared loads
  explain even less than the barriers.
- **fast** is bit-exact but only **1.008× / 1.006×** (~+1 %) — far below the bar.
- **precomp** bit-exact: 0.945× / 1.057× (slower ratio1, +6 % ratio2) — asymmetric, not kept.
  **pp** bit-exact: 0.863× / 0.880× — slower both ratios.
- **NO-CHANGE stands:** no bit-exact arm reaches 1.2×; no kernel change.

## 4. 4-sg shared-tensor tile probe (from 165, not re-run — isolated probe)

`matmul2d<16x32x512, execution_simdgroups<4>>` with tensor-handle inputs runs **129.2 TOPS**
single-op in isolation (`~/m165/probe4.mm`; equal to the 124 TOPS single-sgroup peak, K=512
reduced internally). But its destination cooperative tensor is 8 floats/thread and only 2 of 4
sgroups own the 512 scores (a head's 32 keys split 16/16 across sgroup 0/1 → 2-way cross-sgroup
reduce + 4-lane shuffles, not the current per-sgroup layout); MPP static asserts restrict
cooperative-input tiles to M,N ∈ {16,32}, K ∈ {16,32}; a 16×512 PV cooperative destination is
64 floats/thread but its per-head mapping is implementation-defined; 64-head/TG needs 256
float accumulators/thread. It remains a tile rewrite for RC4+1, not an incremental lever.

## 5. Landed / verified

- **Code:** `tools/bench165.mm` only (seven arms including restored `persistent`, kw CPU-model
  comparison, stale `vs 164` column dropped, whole-array input hashes); no `libr4d/*` or engine
  change, no fixture (no numeric change).
- **Artifacts:** `~/m165c/` (`bench165.mm`, `r4d_ds41_attn.metal`, `bench165`, `bench165.out`,
  `bench165_M256.out`); 165b artifacts remain in `~/m165b/`, old 165 artifacts in `~/m165/`.
- **Mac:** bench run directly on the GPU; engine untouched, daily `:8000` left up, `:8020`/`:8010`
  untouched.
- **Gate:** [165b lineage for honesty: code commit `8c3be077` gate **861fe2fd4a2cd45e PASS**; its
  final tip `0a63f8f4` gate **89ab1303c2f5571a PASS** — both stated, no drift.] For 165c: code commit `326cb7a3` gate
  **e24d142dca22d9ac PASS** (build-host 198 tests after the ccache `__FILE__` trap `text/quant/recipe`
  `.o` rebuilt with `CCACHE_DISABLE=1`; build-mac 144.4 s, smoke-mac `radiance-on-mac-ok`); docs
  follow-up re-gated **9fef90e5be6ca0ed PASS** on `89b54218` (the final tip).
