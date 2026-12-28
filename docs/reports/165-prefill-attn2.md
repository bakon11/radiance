# 165 — prefill 3k: attention second lever (4-sg shared-tensor tile / phase overlap), NO-CHANGE

**Branch:** `night/165-prefill-attn2` · **Base:** `main` @ `2ca8f262` (rc3 + 162 + 163 + 164).
**Rollback:** none — no kernel change landed (tree `libr4d/*` is 164's exact tip).

**Result (NO-CHANGE):** no bit-exact lever reaches the ≥ 1.2× row-bench bar (needed ≤ 7.42 ms
ratio1 / ≤ 7.92 ms ratio2 from 8.90 / 9.51 ms). The kernel is **lockstep on the per-block
cross-sgroup partial-exchange barrier**, and that barrier is the whole 1.6× gap: removing it
(ablation, not correct) gives **7.11 / 7.18 ms = 1.252× / 1.324×** — the first thing that clears
the bar — while every exact change measured is ≤ 1.10× on one ratio and neutral/negative on the
other (`fast` 1.017/1.005, `precomp` 0.994/1.099, `pp` 0.889/0.889, persistent cooperative
tensors 0.965/0.960). The named 4-sg shared-tensor tile is the right lever but needs a tile
rewrite: MPP `matmul2d` with `execution_simdgroups<4>` runs 16x32x512 at **129.2 TOPS** in
isolation (`~/m165/probe4.mm`), yet its cooperative destination spreads the 16×32 scores over
two sgroups (capacity 8/thread) and only accepts tensor-handle inputs, so softmax/PV layout is
a redesign, not an incremental edit. Bench committed: `tools/bench165.mm` (all arms bit-exact
where claimed, 0/201 326 592 diffs).

## 1. Row bench (`tools/bench165.mm`, M=6144 H=64 D=512 nk=640, 515.4 GFLOP/call)

Same shape/harness as `tools/bench164.mm` (`~/m165/bench165`, `~/m165/bench165.out`), source-
substitution arms compiled per arm and output compared bit-for-bit to the unmodified kernel:

| arm | ratio1 | ratio2 | vs 164 (1.2× bar) | bitdiff |
|---|---:|---:|---:|---:|
| full (164 K=32) | 8.85 ms (58.2 TFLOPS) | 9.53 ms (54.1) | 1.005× / 0.998× | 0 |
| **nobar** (all `threadgroup_barrier` removed — timing floor, races) | **7.11 ms (72.5)** | **7.18 ms (71.7)** | **1.252× / 1.324×** | 73.5M / 71.8M |
| nopart (4-sgroup sum: 4 shared loads → 1; timing ablation) | 8.33 ms | 9.03 ms | 1.068× / 1.053× | 0 |
| **fast** (K=32 keys loaded branch-free when a block's 4 keys share a mode) | **8.75 ms (58.9)** | **9.46 ms (54.5)** | **1.017× / 1.005×** | **0** |
| precomp (all-block descriptor table in shared, 128-thread fill + fast) | 8.95 ms | 8.66 ms (59.5) | 0.994× / 1.099× | 0 |
| pp (ping-pong partial buffer + end barrier removed) | 10.02 ms | 10.70 ms | 0.889× / 0.889× | 0 |

- **fast** is the only clean win found (bit-exact, +1.7 % row bench ratio1) and is far below the
  bench bar; **precomp** is asymmetric (ratio2 −9 %, ratio1 +1 % neutral) → not kept.
- **pp** (ping-pong `partial[2]` + drop the end-of-block barrier) is 11 % slower: the dynamic
  partial-buffer base/index change costs more than the barrier it saves (measured, both ratios).
- Persistent cooperative tensors (candidate: block-constant QK left + the 4 PV destinations kept
  as cooperative tensors across blocks instead of `acc[4][2]` fragments; bitdiff 0) measured
  9.27 / 9.96 ms = **0.965× / 0.960×**: the register-fragment staging copies are cheaper than
  holding cooperative tensors live across the block loop.
- Earlier ablations from this slice (not committed; same base): removing only the end-of-block
  barrier 8.63 / 9.28 (1.04×/1.03×); removing only the descriptor barrier 8.90 / 9.55 (no
  change); removing descriptor + end while keeping the partial barrier 8.60 / 9.27. So the
  **partial-exchange barrier alone costs ~1.45 ms (ratio1) / ~2.38 ms (ratio2)**; the other two
  barriers together ~0.3 ms. `nopart` shows only ~0.56 / 0.50 ms of that is the 4-way shared
  loads themselves; the rest is sgroup lockstep (no cross-block overlap).

## 2. Why the 4-sg shared-tensor tile did not land (probe, `~/m165/probe4.mm`)

`matmul2d<16x32x512, execution_simdgroups<4>>` with tensor-handle inputs (`tensor(ptr, extents,
strides)`, Q from device memory, keys from a shared tile) runs **129.2 TOPS** single-op in
isolation (2 sgroup waves, 24576 TGs) — equal to the 124 TOPS single-sgroup peak, and it reduces
K=512 internally. But (all from the probe's destination-coordinate dump):
- destination cooperative tensor capacity is 8 floats/thread but only **2 of the 4 sgroups**
  (64 threads) own the 512 scores: each thread owns 4 keys × 2 heads (`r` and `r+8`), and a
  head's 32 keys are split 16/16 across sgroup 0/1 → softmax needs a 2-way cross-sgroup reduce
  plus 4-lane shuffles (not the current per-sgroup layout);
- `get_destination_cooperative_tensor` with `execution_simdgroups<4>` takes tensor handles, and
  MPP static asserts restrict cooperative-input tiles to M,N ∈ {16,32}, K ∈ {16,32};
- the full 16×512 PV output as one 4-sg cooperative destination is 64 floats/thread (= the
  current acc), but its per-head element mapping is implementation-defined, so the online
  rescale/output store needs `get_multidimensional_index` mapping or a new store path;
- the 64-head-per-threadgroup variant (sharing key loads across the 4 head blocks = 4× less key
  traffic) needs 64×512/128 = 256 float accumulators/thread — over the register budget.
That is a tile rewrite (M=16 heads × all 512 dims per sgroup, 2-way key split) for RC4+1, not a
second lever on top of 164.

## 3. Landed / verified

- **Code:** none — `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm` unchanged from
  `2ca8f262`; bench `tools/bench165.mm` added (not built by the gate).
- **Not run (NO-CHANGE):** paired `:8020` A/B (no engine change → no prompt/decode/md5 arms),
  no `rec165` fixture (no numeric change; 164's kbench floors stand), no rollback flag needed.
- Artifacts `~/m165/` (`base.metal`, `bench165.mm`, `bench165`, `bench165.out`, `cand1.metal`,
  `mma_probe*`, `probe4*`, `vars/` with every tested substitution + `attn_k32*.metal` copies).
- Mac state: no engine served on `:8020`; daily `:8000` stopped and left **down**; `:8010` never
  touched. Gate **5991e38a65aaacf8 PASS** on `7e84f724` (ccache `__FILE__` trap objects
  `text/trigger/quant/recipe_test.cpp.o` rebuilt with `CCACHE_DISABLE=1` after first FAIL
  `13586f549c27b6ab`; build-mac 146.6 s, smoke-mac `radiance-on-mac-ok`); docs-only follow-up
  re-gated **af60db0924b0e3d1 PASS** on `e5b2e73b` (the final tip). Fork `night/165-prefill-attn2`
  pushed (no `-f`); **no merge**.
