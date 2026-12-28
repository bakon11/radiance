# 165b — prefill 3k attention barrier bench fix (165 review reject): NO-CHANGE stands

**Branch:** `night/165b-bench-fix` · **Base:** `main` @ `efc1ac9a`.
**Rollback:** none — no kernel change (bench-only fix; `libr4d/*` untouched).

**Result (NO-CHANGE):** 165's bench (`tools/bench165.mm`) had two review-reject bugs, both fixed
here: (1) `bench()` bound the `ds_attn_widen_lf8` dispatch with `bs[0..2]` = qb/wc/wbt instead of
the kernel's cc/cbt/kw at buffers 0/1/2 (kernel `r4d_ds41_attn.metal:5538`), so kw was never
filled and the 1.5 KB `wbt` took ~6.3 MB of GPU writes (clobbering adjacent cu/sink/sel);
(2) the bitdiff compare never re-loaded the full arm into `ob_ref`, so every arm compared its own
output against itself. With both fixed on the correct inputs, **no bit-exact arm reaches the 1.2×
row-bench bar** and the old "barrier is the whole 1.6× gap" conclusion does **not** survive:
removing all barriers (`nobar`, racy) gains only **1.037× / 1.152× vs full** on the corrected
harness. **NO-CHANGE still stands** (no kernel change; `libr4d/*` identical to `efc1ac9a`).

## 1. What was broken / fixed in `tools/bench165.mm`

1. **Widen dispatch buffer order:** `ds_attn_widen_lf8` takes
   `cc [[buffer(0)]], cbt [[buffer(1)]], kw [[buffer(2)]], a [[buffer(3)]]`; the bench passed
   `bs[0]`, `bs[1]`, `bs[2]` (= qb, wc, wbt). Now binds `bs[4]`, `bs[5]`, `bs[11]` (= cc, cbt, kw),
   matching the engine (`bufs[4]`, `bufs[5]`, `kwb`). The main `ds_attn_sparse_sink_nax_lf8_ws`
   dispatch (12 buffers + `a` at 12) was already correct against `DSNX_KARGS_W`.
2. **Real bit-compare:** before each arm's compare the full kernel (`pipes[0]`, with widen) is
   re-run into `ob_ref`; the arm then runs into a fresh `obv`; `o1` is re-read from `ob_ref`.
   Every non-full row is now a real compare against a freshly computed full-kernel reference
   (clean input, same command-buffer sequence as the timing loop, 1 rep).
3. **Input/fill checks added:** after each ratio's timing loop the bench verifies kw against a CPU
   model of the widen kernel (`e4a` decode + bf16 RNE, Metal NaN canonicalisation) and checks the
   host-initialised inputs were not clobbered.

## 2. Corrected row bench (`~/m165b/bench165`, M=6144 H=64 D=512 nk=640, 515.4 GFLOP/call)

Tree `libr4d/r4d_ds41_attn.metal` verbatim (md5 `4b1a31c9…`, == `~/m165/base.metal`); arms are
source substitutions compiled per arm. Output saved `~/m165b/bench165.out`:

| arm | ratio1 (TFLOPS) | ratio2 (TFLOPS) | ×full r1 / r2 | bitdiff r1 / r2 (of 201,326,592) |
|---|---:|---:|---:|---:|
| full (164 K=32, reference) | 7.64 ms (67.4) | 8.13 ms (63.4) | 1.000 / 1.000 | 0 (ref) / 0 (ref) |
| nobar (all `threadgroup_barrier` removed — racy timing floor) | 7.37 ms (69.9) | 7.06 ms (73.0) | 1.037 / 1.152 | 46,222,282 / 55,245,687 |
| nopart (4-sg partial sum 4 shared loads → 1; timing ablation) | 7.06 ms (73.0) | 7.56 ms (68.2) | 1.082 / 1.075 | 16,214,887 / 17,419,484 |
| fast (K=32 keys branch-free when a block's 4 keys share a mode) | 7.57 ms (68.0) | 8.04 ms (64.1) | 1.009 / 1.011 | 0 / 0 |
| precomp (all-block descriptor table in shared, 128-thr fill + fast) | 8.07 ms (63.9) | 7.68 ms (67.1) | 0.947 / 1.059 | 0 / 0 |
| pp (ping-pong partial buffer + end-of-block barrier removed) | 8.82 ms (58.5) | 9.23 ms (55.8) | 0.866 / 0.881 | 0 / 0 |

`nobar` diff count varies run to run (races: 45.5–55.2M observed); `nopart` is exactly
16,214,887 / 17,419,484 (matches the review's independent re-run and confirms the compare is
real); `fast`, `precomp`, `pp` are genuinely 0-diff vs the reloaded full arm.

**Checks (M=6144):** ratio1 `kw_nz=6,188,653/6,291,456`, `kw_bad_cpu=0` (every kw element equals
the CPU widen model; the 102,803 zero bytes are E4M3 zero codes / zero scale / bf16 zero low
bytes, not unfilled data); ratio2 `kw_nz=3,094,503/3,145,728`, `kw_bad_cpu=0`.
`cu=0,6144`, `sink0=4.4900`, `pos[M-1]=6143`, `sel0=0` (ratio1) / `-1` (ratio2), `inputs_ok=1`.
M=256 sanity: `kw_bad_cpu=0`, `pos[255]=255`, `inputs_ok=1`.

**Why the "vs 164" numbers moved:** `tools/bench164.mm` has the **same widen binding bug**
(`bench()` binds its widen pass with `bs[0..2]` = qb/wc/wbt, bench164.mm:220-223), so its
8.90 / 9.51 ms baseline was measured on the same degenerate zero-kw inputs. The `full` arm here
is 164's exact kernel, so its 7.64 / 8.13 ms shows the old baseline was a broken-input harness
artifact (bench still prints a hard-coded `vs 164` 8.90/9.51 column — ignore it; the only valid
comparison on this harness is arm vs full). The 1.2× bar's absolute thresholds rest on that
stale baseline; on the corrected harness no arm is 1.2× vs full.

## 3. Verdict (corrected)

- **Barrier ablation is not the whole gap:** with every barrier removed (`nobar`, incorrect
  races), the kernel is only **7.37 / 7.06 ms vs 7.64 / 8.13 full = 1.037× / 1.152×**; most of the
  gap remains with zero synchronisation. The earlier "nobar 7.11 / 7.18 = 1.252× / 1.324×" (and
  "barrier is the whole 1.6× gap") was on zeroed kw.
- **nopart** (not bit-exact, ~16–17M diffs) is 1.082× / 1.075× — the partial-sum shared loads
  explain even less than the barriers.
- **fast** is bit-exact (0 diffs) but only **1.009× / 1.011×** (~+1 %) — far below the bar, not a
  meaningful win (previous +1.7 % claim was on broken data).
- **precomp** bit-exact: 8.07 / 7.68 ms = 0.947× / 1.059× (slower ratio1, +6 % ratio2) —
  asymmetric, not kept. **pp** bit-exact: 0.866× / 0.881× — slower both ratios.
- **NO-CHANGE stands:** no bit-exact lever reaches the bar; no kernel change.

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

- **Code:** `tools/bench165.mm` restored from `night/165-prefill-attn2` @ `bcd12402` and fixed
  (widen binding + real compare + kw/inputs checks); no `libr4d/*` or engine change, no fixture
  (no numeric change).
- **Artifacts:** `~/m165b/` (`bench165.mm`, `r4d_ds41_attn.metal`, `bench165`, `bench165.out`,
  `bench165_M256.out`); old 165 artifacts remain in `~/m165/`.
- **Mac:** bench run directly on the GPU; engine untouched, daily `:8000` left up, `:8020`/`:8010`
  untouched.
- **Gate:** **861fe2fd4a2cd45e PASS** on `8c3be077` (ccache `__FILE__` trap
  `text/trigger/quant/recipe` `.o` rebuilt with `CCACHE_DISABLE=1`; build-mac 129.7 s, smoke-mac
  `radiance-on-mac-ok`); docs-only digest commit follows (no code change).
