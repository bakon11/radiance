# 145 — long-context prefill: index_score candidate-block gather

**Branch:** `night/145-prefill-indexer` · **Base:** `mac/metal` @ `21e556af` (code tip gate
`6453bbce48b76541`; no pre-edit re-gate) · **No merge**

**Result: 130k `index_score` family 16 867.5 → 12 385.1 ms (−26.57 %, target ≥25 % met; stretch
≥40 % missed). 130k unprofiled `prompt_ms` 69 676.4 → 65 198.9 ms (−6.43 %); 22k flat (kernel
path unchanged, gate off below live 32 768). Bit-exact at every kept position (row bench diff 0,
kbench rec145 80/80 exact, spec-OFF 22k/130k md5 identical both arms).**

## 1. What the tip runs at 130k

Fresh quiet `:8020` serve (`mac-daily.yaml` copy, port 8020, `profile-ops: true`,
`RADIANCE_PROFILE_EVERY=1`, spec ON, `max_tokens 4`, 130 099-token prompt; `:8000` listener down).
The growth term is still the indexer stack: `index_score` 15 480.4 ms of the 21-chunk prefill
(cumulative step 20 table), `index_topk` 1 126.1 ms, `index_candidates` 261.1 ms; family total
16 867.5 ms (142 bar: 15 512.2 + 1 125.0 + 259.0 = 16 896.2; matches). Per-chunk `index_score`
is linear in live compressed reach (same shape as 142).

The model graph: 8 indexer source layers — ratio-2 at layers 2, 8, 14; ratio-1 at 20, 24, 28, 32,
36; `candidate_source_layer_id=20`, `candidate_block_size=8`, `candidate_topk_blocks=2048`,
`index_topk=512`, index key format `e4m3_ue8m0_32` (kf8), H=32 D=128. Layer 20's
`index_candidates` writes `keep` (bit a block of 8 positions); layers l>20 already hand `keep` to
`index_topk` (`arch/deepseek41/deepseek41.cpp` `i_score` ~3970-4010, ~4530-4570) but **not** to
`index_score` — so all five ratio-1 layers and three ratio-2 layers still full-scanned every
chunk (gather not applied before scoring). `index_topk` filters keep; `index_score` did not.

## 2. Lever mapped from mlx-serve #1574

`idx_nax_wide_gather` (skips blocks the topk/candidate stage excluded) maps onto the
candidate-consuming indexer layers l = 24, 28, 32, 36 (`uses = c.cand >= 0 && c.cand < l`,
layer 20 ratio-1). I took the gather lever only and left the wider-NAX tile / unrolled-K
(`idx_nax_wide`) out of scope (one lever).

**Mechanism.** `index_score` gains an optional `block` param (`RAD_SP_IO`, 0 = full scan) and an
optional `keep` input operand (`RAD_SO_INO`; absent when no block). With `block=8` and a keep mask,
positions of unkept blocks score `-inf` and are not dotted; kept positions keep the exact per-`d`
fma order of `ds_index_score_q4` (same bits). Metal kernel `ds_index_score_q4` splits the row's
blocks over grid.y parts (same parts as slice 142), lists the part's kept blocks with an
atomic count into a threadgroup array (≤2048 kept blocks — candidate `topk_blocks` ≤2048 and arch
gates `cand_blocks <= 2048`), fills unkept blocks' columns with `-inf`, and runs the original
q4 dot body only on kept block positions. Host gate (`index_score_m`): `block==8 && keep && kf8 &&
H==32 && sc->shape[1] >= 32768 && index_score_q4_on() && index_keep_on()`. Rollback / A/B env:
`RADIANCE_INDEX_KEEP=0` (full scan `block=0`; the base kernel path is otherwise untouched).
Arch declares/parses `block` + keep only on gather layers (`uses && m.keep &&
c.cand_block == 8 && c.cand_blocks <= 2048`); other models/layers keep the old 7-operand form.
Schema shapes updated in `libr4d/r4d_ds41_sparse_shapes.inc`, `libr3d/r3d_shapes.cpp`,
`libref/ref_shapes.cpp`; `libref` reference skips unkept blocks identically.

**Band reached / not reached.**
- Reached: ratio-1 layers l>20 (`24, 28, 32, 36`) — these run in the CED band pass (`cut=20`), on
  the band's rows; plus decode rows at live width ≥32 768 (M<64, grid.y parts 128; the 4-token
  decode tail shows a small index_score delta).
- Not reached: the candidate producer layer 20 (its own score is full scan), the encoder pass
  rows of l≤20, all ratio-2 layers (2, 8, 14; no candidate mask at that ratio — `uses` is
  ratio-1 only), and generic/bf16-index paths and non-H32/non-kf8 kernels. Every unkept position
  on a reached layer is `-inf`; kept positions are bit-equal.
- `RADIANCE_INDEX_SCORE_Q4=0` rolls back to the older `ds_index_score` kernel, which has no
  gather branch (it scores full; `index_topk` still applies `keep`, so the selection is
  unchanged); the `-inf` contract on unkept columns then only holds on the q4 kernel.

## 3. Row bench (committed kernel)

`tools/bench145.mm` (committed; header carries the clang++/run commands) loads the committed
`libr4d/r4d_ds41_attn.metal` (sha256 `5468ad2f75b4aa0fd68b98a8daf30447d462fcb052d310c3e763c789e1fd63f4`)
on the Mac M5 Ultra, 9-rep medians, 2048-of-nb blocks kept per row (candidate-style mask):

    xcrun clang++ -O2 -std=c++17 -framework Metal -framework Foundation \
      tools/bench145.mm -o /tmp/bench145
    /tmp/bench145 libr4d/r4d_ds41_attn.metal 9

| ctx | parts | full scan ms | gather ms | speed | kept bitdiff | unkept != -inf |
|---:|---:|---:|---:|---:|---:|---:|
| 22 147 | 8 | 2.619 | 2.022 | 1.29× | 0 | 0 |
| 22 147 | 32 | 2.619 | 2.046 | 1.28× | 0 | 0 |
| 130 099 | 8 | 14.298 | 2.064 | 6.93× | 0 | 0 |
| 130 099 | 32 | 14.117 | 2.150 | **6.57×** | 0 | 0 |

`badkept=0` on 4 194 304 kept positions per case (8 388 768 across both 130k parts cases);
`badunkept=0` — every unkept column is exactly `-inf`. Full-scan arm 2.619 ms at 22k / 14.117 ms
at 130k matches 142's q4 baseline (2.625 / 14.322), so the added threadgroup lists did not slow
the block-0 path.

## 4. 130k profile before/after (same binary; `RADIANCE_INDEX_KEEP=0` vs default)

Base arm reproduces the base build's kernel path (`block=0`), so this is the paired same-window
before/after. Per-chunk family ms (index_score + topk + candidates total; index_score in
parentheses):

| chunk | before | after | Δ | index_score before → after |
|---:|---:|---:|---:|---:|
| 0 | 175.7 | 175.8 | +0.1 % | 154.3 → 154.4 |
| 1 | 193.8 | 193.6 | −0.1 % | 179.0 → 179.1 |
| 2 | 269.0 | 267.5 | −0.6 % | 248.2 → 247.4 |
| 3 | 343.1 | 342.8 | −0.1 % | 316.3 → 316.0 |
| 4 | 414.0 | 340.0 | −17.9 % | 382.5 → 308.9 |
| 6 | 561.1 | 435.3 | −22.4 % | 517.7 → 392.4 |
| 8 | 707.7 | 529.8 | −25.1 % | 652.9 → 475.1 |
| 10 | 854.5 | 625.0 | −26.9 % | 787.1 → 558.1 |
| 12 | 1 002.2 | 721.7 | −28.0 % | 921.3 → 641.0 |
| 14 | 1 151.7 | 819.0 | −28.9 % | 1 056.1 → 723.1 |
| 16 | 1 298.4 | 915.4 | −29.5 % | 1 188.5 → 805.0 |
| 18 | 1 447.1 | 1 012.7 | −30.0 % | 1 322.2 → 886.9 |
| 19 | 1 518.7 | 1 056.9 | −30.4 % | 1 391.1 → 929.0 |
| 20 | 423.7 | 227.2 | −46.4 % | 386.3 → 189.7 |
| **sum** | **16 867.5** | **12 385.1** | **−26.57 %** | **15 480.4 → 10 999.1 (−28.95 %)** |

Chunks 0–3 are flat because `live = min(max_ctx/r+1, (max_ctx_len+max_q_len)/r+1) < 32 768`
there — host gate leaves the exact base path (same family and test-family calls). From chunk 4
on the gate fires and the reduction grows with live reach (mask density = 2048 topk blocks over
nb live blocks falls: chunk 18 density ~14.8 %, chunk 20 higher reach → −46 %). At chunk 18 the
ratio-1 score calls drop 826.6 → 391.2 ms (−52.9 %) across 44 candidate-consuming band calls of
68 ratio-1 calls; ratio-2 (`495.5 ms`) and `index_topk`/`index_candidates` are unchanged. The
call accounting: layer 20 (full scan, 24 calls) + 4 gather layers (CED band rows, 44 calls).
Family sum family = 16 867.5 → 12 385.1 ms (−4 482.4 ms, −26.57 %). Profiled `prompt_ms`
71 429.8 → 65 342.0 ms (−8.52 %).

## 5. Unprofiled A/B and 22k regression check

Quiet `:8020`, same config; `:8000` down, server killed after every arm; no other client.

| row | arm `KEEP=0` (before) | arm default (after) | Δ |
|---|---:|---:|---:|
| 130k prompt_ms spec ON (130 064 pt) | 69 676.4 | 65 198.9 | **−6.43 %** |
| 22k prompt_ms spec ON, warm-state pairs | 10 868.4 | 10 843–10 851 | −0.14…−0.23 % |
| 22k prompt_ms spec OFF, warm-state pairs | 12 137.8 | 12 142.4, 12 253.1 | +0.04…+0.95 % |
| 22k profiled index family | 541.3 | 543.7 | +0.4 % (noise) |

22k never takes the gather path: `live` = 22 082 < 32 768, so `args.block=0` and the kernel is
the same instruction path in both arms; the family and prompt rows are equal within profile /
boot noise. Boot state moves the absolute 22k rows (cold first-boot `already held` 119 GiB reads
12 765–13 643 ms in both arms; warm 273–282 GiB reads 10 843–10 868 ms spec ON) — no >2 %
regression in any warm pair, and the identical kernel path rules out a real one. 130k prompt
improved −6.43 % (spec OFF 130k: 59 955.1 → 55 539.3 ms, −7.36 %, `cache_n=22048` prompt 108 051).

## 6. Exactness

- **Content md5, both arms, 22k and 130k.** spec-ON paired runs: 22k `b4892c858d370a8376d9c5674ed8e573`
  both arms (spec-ON content varies per boot as 132/135/138 note; within the paired runs equal);
  130k `cc6c3a485fa86b62502238edffc13963` both arms. spec-OFF (seeded greedy, deterministic):
  22k `7e6de7fe85a11d871afa0b21c2deb7a4` in both arms and all 4 repeats; 130k
  `f6d2c105fe70cd8f5a2aeedc6660efc9` both arms. (Both arms are the same binary; keep off is the
  rollback arm.)
- **Row bench:** see §3 — `badkept=0`, `badunkept=0`.
- **kbench rec145_index_gather.rkb** (new 40-case fixture; `block=8`, kf8, H=32, D=128, ratio=1,
  width=32 769, keep even-block mask `0x00555555`, M=1,2,4,8,16,32,64,65): **80 checked, 80
  passed, 0 failed, 0 skipped, 0 diverged, 0 capped; worst rel_l2 = 0.000e+00** exact. Rollback
  arm `RADIANCE_INDEX_KEEP=0`: 72 passed, 8 failed (the 8 block-8 device points) — the fixture
  discriminates the gather branch. `rad-kbench --kv-cache-dtype fp8` option added so the
  fixture records the kf8 form; manifest `data/kbench_rows/rec145_index_gather.md`, coverage
  ratchets for libr4d/libref, sha256 `504b3a7eda4ee42be356d2eaf6206d858b41c36114a1e1fb5723d626fb7bd40b`.
- **kbench floors (Mac build, final gate tree):** rows_ggml 22/22 (1.824e-06); rec78 40/40
  (4.418e-05, 40 capped); rec91c_attn_m3 56/56 (1.404e-04); rec91c_attn 144/144 (4.236e-04);
  rec74 30 checked **29/30** (pre-existing mhc_mix hc=8 fail) + `--op index` **10/10 exact
  0.000e+00**; rec93b_prefill 16/16 (1.886e-02); rec97_nax_i8 4/4 (1.886e-02); rec113_dec256 8/8
  (1.652e-05); rec116_slots 8/8 (7.785e-05); rec121_attn_dec 8/8 (5.307e-05); rec140_attn_dec
  12/12 (5.307e-05, 2 vacuous); rec141_fuse 14/14 (1.952e-04); rec145 80/80 exact 0.

## 7. Gate / push

- Host build tests: 202/202 passed, 0 failed (2 known skips). First gate run failed build-host
  on a compile error (`gather` shadowed an existing lambda in `step`; renamed `cand_gather`).
- Code commit `cfc7ba54` **gate `ffb981d8977c4888` PASS** (build-host 202/202, build-mac,
  smoke-mac `radiance-on-mac-ok`). Docs commit (report/task/MEMORY/bench-header) gate digest is
  recorded in the final summary line; fork `night/145-prefill-indexer` pushed, `ls-remote` =
  `rev-parse`. No merge.
- Mac harness: `:8000` listener stopped before any `:8020` serve/build and kept down; `:8020`
  dead after every arm; daily restored once and smoked (`back online.`) at the end; lease
  touched after done. Shared tree `~/ai/src/radiance-mac` built with
  `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh`; bench ran the committed
  `libr4d/r4d_ds41_attn.metal`.

## 8. Skipped / risks

- Target ≥25 % met at −26.57 %; stretch ≥40 % **not** met (would need the wider-NAX `idx_nax_wide`
  lever on the untouched ratio-2/full-scan layers, or lower density). Stretch prompt ≤64 s not
  met (65 200 ms); 175k TTFT not measured (time-box).
- Kernel list holds ≤2048 kept blocks; arch gates `c.cand_blocks <= 2048`; contract is in
  `abi/rad_op_schemas.h` index_score doc. A direct hand-built op with `block=8` and >2048 kept
  bits would truncate.
- `RADIANCE_INDEX_SCORE_Q4=0` old kernel has no gather branch (scores full, topk keep still
  filters; unkept columns finite).
- Threadgroup memory grew by the 4 KiB list (static in kernel); row bench full-scan at 22k/130k
  matches 142 baseline; no regression measured.
- Unrelated 22k other-family variance ±10 % (boot/holder state) seen in single rows; the paired
  warm pair and identical kernel path bound the regression.
