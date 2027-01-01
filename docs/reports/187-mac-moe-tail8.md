# 187 — Mac prefill MoE: 8-row tail tier for q128w2 (`gg_nax_moe_dev_iq2/iq3_q128w2`)

**Status:** NO-CHANGE — bench-only, no `libr4d/*` kernel change. Two tail-only 8-row designs on `tools/bench187.mm` both missed the row gate: gate_up_iq2 real **0.994×** (design 2 per-warp tile tail8) and **0.997×** (design 1 chunk-level tail8) vs base q128w2, against the ≥ **1.02×** bar; every other shape measured **0.986–0.995×** (against ≥0.995×), bit-identical `diff 0` / `nonfin 0` everywhere. `.metal` sha256 unchanged `b1ad79ba99432cee4a1482727fa8076ed6796d8e3731e11a2f013d4e30707512`; rollback none (no host change); no merge.
**Size:** L · **Base:** `mac/metal` @ `9ea94749` (184 merged) · **Branch:** `night/187-mac-moe-tail8` · **Date:** 2027-01-01

## 1. What was tried (bench-only, two tail designs)

The 184 q128w2 path (`gg_q128_stage64c` + `gg_q128_w_c_chunk` + `GG_NAX_MOE_DEV_Q128WC_KERNEL`, hot-first `ey=ne−1−tg.y`, 256 threads, 16×64×128 warp tiles) was left verbatim in
`libr4d/r4d_ds41_ggml_i8.metal` and `libr4d/r4d_ds41_ggml_metal.mm` (no host edit, no env). Two
candidate kernels were appended only in the scratch bench source `~/m187/tmp187.metal`
(`cand187.metal` sha256 `cd01959ca9cdab88651c989f08a2ee2b00be43fac6908a6998a008e654de5461`; `tmp187.metal` = repo metal + appended candidates, sha256 `dc357669f981ebbbfdb4b8041079350c008f42ccfd577e1c682c63e581709d31`):

1. **Design 1 — chunk-level tail8 (`gg_nax_moe_dev_iq2/iq3_q128w2t8b`).** The 184 chunk loop is unchanged; only when an expert's whole remaining chunk is 1..8 rows, it calls a minimal 8×64×128 warp tile (`gg_q128_w_tail8<T>`) with the same `gg_q128_stage64c` staging, same double-buffer 144 pitch, same reverse `ey`, and same per-128-K fma chain. Covers the 75 experts whose last chunk remainder is 1..8.
2. **Design 2 — per-16-row-tile tail8 (`gg_nax_moe_dev_iq2/iq3_q128w2t8`).** Keeps the 184 128-row chunk body (`gg_q128_w_c_chunk`/`gg_q128_stage64c`) as-is for all non-tail chunks (including uniform96, rows%16==0 → 0.994–0.995× control). Only a chunk with `rows % 16` in 1..8 calls a mod-16-aware copy of the chunk (`gg_q128_w_tc8<T>`, same staging/barriers/loop): inside it, the warp whose remaining rows are 1..8 runs an 8×64×128 tile instead of 16×64×128; full/9..16 warps keep 16×64×128. Covers all **201** partial 16-row tiles whose remainder is 1..8 (= 1,608 rows = 4.36 % of T, the whole audited 16→8 gap; audit recomputed: tail8_tiles=201, T=36871 active=347 zero=37 hot>160=59).

The 8×64×128 descriptor (`matmul2d_descriptor(8,64,128,...)`, `execution_simdgroup`) was probed on Mac first (`~/m187/probe8`, `probe9`): layout cap 32, numeric match, and micro (grid 72×384 × 40 iters) m16x64_w1 **1.935 ms** vs m8x64_w1 **1.087 ms** (0.56×), m8x32_w2 1.399 ms, m16x64_w8 8.142 ms.

## 2. Row bench (`tools/bench187.mm`, 9 reps, quiet)

The benchmark is committed at `tools/bench187.mm` (sha256 `ffe9d55e8128b5306266d78df965e7f1b748a1cb7c2496be4eedb943c9a4b1a5`), compiled on Mac with
`clang++ -O2 -std=c++17 -framework Metal -framework Foundation bench187.mm -o ~/m187/bench187`, run against `~/m187/tmp187.metal` (candidate source; repo metal sha quoted above). Quiet window: lease `/home/don/.hermes/cache/scratch/daily_window.lease`, `pkill -STOP -f "agentic-evals"` (the MLX/eval job that had restarted after the 05:29 Mac reboot), daily `:8000` stopped with a loopback dummy listener, 3-rep GPU warm run then two 9-rep runs (`bench_quiet3a.out` and `bench_quiet3b.out`, reproduced within 0.001×). Command and output digest: `bash /home/don/.hermes/cache/scratch/m187/quiet_bench3.sh` → `ssh ... 'cd ~/m187 && ./bench187 tmp187.metal 9'`; `shasum -a 256 ~/m187/bench_quiet3b.out` = `abd93efb2658110235b55e3b5ade90aef82e3574a46f1e8d5dae70fd49b1094c` (run 3a `dcac34a891706d83154161e3f8e64af0c2dea3899327de5fa2bc3d95303066a9`).

`Apple M5 Ultra maxTgMem=32768 reps=9 threads=256`, `real dist T=36871 active=347 zero=37 hot(>160)=59 tail8_tiles=201`; `base/arm = base/candidate` (higher is faster):

| shape | dist | base_w2 ms | cand_t8 (design 2) ms | base/arm | cand_t8b (design 1) ms | base/arm | ref q128w ms | base/ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gate_up_iq2 | real | 14.603 | 14.691 | **0.994×** | 14.645 | **0.997×** | 15.552 | 0.939× |
| gate_up_iq2 | uniform96 | 11.524 | 11.593 | 0.994× | 11.579 | 0.995× | 12.156 | 0.948× |
| gate_up_iq3 | real | 15.291 | 15.372 | 0.995× | 15.362 | 0.995× | 15.958 | 0.958× |
| gate_up_iq3 | uniform96 | 12.132 | 12.200 | 0.994× | 12.217 | 0.993× | 12.403 | 0.978× |
| down_iq2 | real | 7.222 | 7.319 | 0.987× | 7.282 | 0.992× | 7.709 | 0.937× |
| down_iq2 | uniform96 | 5.748 | 5.796 | 0.992× | 5.805 | 0.990× | 6.123 | 0.939× |
| down_iq3 | real | 7.461 | 7.567 | 0.986× | 7.537 | 0.990× | 7.739 | 0.964× |
| down_iq3 | uniform96 | 6.021 | 6.058 | 0.994× | 6.088 | 0.989× | 6.199 | 0.971× |

Exactness: both candidates vs `base_w2` are `diff 0` / `nonfin 0` / `max|d| 0.0` / `rel_l2 0.0` on every shape/dist (`diff 0/169901568` gate_up real, `0/169869312` gate_up uniform, `0/188779520` down real, `0/188743680` down uniform). Gate bar **≥1.02×** on gate_up_iq2 real: **MISS** (best 0.994×, reachable only with design 2); every other shape ≥ **0.995×**: every row is **0.986–0.995×**, so strict ≥0.995 also missed by 0.5–1.4 % on most rows (gate_up_iq3 real and gate_up_iq2 uniform design1 are exactly 0.995×; down rows 0.986–0.994×).

Unmodified repo `.metal` run: `shasum -a 256 187_metal_repo.metal` = `b1ad79ba99432cee4a1482727fa8076ed6796d8e3731e11a2f013d4e30707512`; `./bench187 187_metal_repo.metal 3` prints `note: ...q128w2t8 missing cand_t8, skipped` / `...t8b missing cand_t8b, skipped`, runs base vs ref and reports `diff 0` on all shapes (`~/m187/bench_repo_metal.out`, sha `05410a10601976663b4d94d02c43030adf1a0ba458a827063f2a6bc7e721cdb6`, reps=3 cold so base gate_up_iq2 16.637 ms vs warm 14.603 ms; only an evidence that committed bench runs repo `.metal`).

## 3. Why neither cleared (diagnosis)

The 8-row MPP tile is genuinely faster in isolation (0.56× single-warp MMA) and the tail is bit-identical, but a q128w2 chunk is staged by all 256 threads (one 32-K unit per thread, `gg_q128_stage64c`) and the staging/barrier workload is shared and constant regardless of the tail warp's row count. Shrinking one tail warp's MMA/apply does not shorten the block critical path when staging dominates; measured against the uniform96 control, the real-shape gain is ~0 (+0.002× design1: 0.997 vs 0.995; 0 design2: 0.994 vs 0.994), while carrying both descriptors (`op16` + `op8`) in one kernel costs ~0.5–0.6 % across every shape. The audited 4.36 % rows would save at most ~3.5 % of warp-tile work (201/2484 × 44 % descriptor time), and after staging overlap / codegen it came out ≤ ~0.7 % slower than base. So the narrow tail-only lever cannot reach ≥1.02×; stretch ≥1.04× also not met.

## 4. Rollback / host / kbench / A/B

- No `libr4d/*.metal` or `libr4d/r4d_ds41_ggml_metal.mm` edit, so no `RADIANCE_MOE_TAIL8` rollback was needed (NO-CHANGE path); decode slots, attention/indexer, q128w, 184 `stage64c` body, hot-first dispatch and non-MoE kernels untouched.
- Paired quiet engine `:8021` A/B and a new `RADIANCE_MOE_TAIL8` host gate were skipped because nothing landed (card "If landed:" branch).
- kbench floors on the final Mac build (`~/ai/src/radiance-mac-187/build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture <rkb> --all-rows`, output `~/m187/kbfloors187.out`, sha256 `25c74d0f8070984be63197e24994791629e2f7d4bee756d301eb642d7526cd9d`): rec93b_prefill **16/16** (worst 1.886e-02), rec97_nax_i8 **4/4** (1.886e-02), rows_ggml **22/22** (1.824e-06), rec78 **40/40** (4.418e-05), rec91c_attn_m3 **56/56** (1.404e-04), rec91c_attn **144/144** (4.236e-04), rec74 `--all-rows` **30 checked, 29 passed, 1 failed** (pre-existing `mhc_mix hc=8` exact miss, 9.284e-08, same as 184/base), rec74 `--op index` **10/10** exact 0.0, rec113_dec256 **8/8** (1.652e-05), rec116_slots **8/8** (7.785e-05), rec121_attn_dec **8/8** (5.307e-05), rec140_attn_dec **12/12** (5.307e-05), rec141_fuse **14/14** (1.952e-04). All match 184's base floors; the final tree's kernel set/source is the 184 base (`.metal` sha b1ad79… unchanged); no rec187/kernel change.

## 5. Gate, isolation, daily restore

- Gate recipe `workflow/recipes/radiance-mac-187.json` (build-host + build-mac + smoke-mac on isolated `MAC_SRC=ai/src/radiance-mac-187`): first run `d6dd8408556cd150` failed only the known ccache `__FILE__` `text_test`/`quant_test`/`recipe_test` trio in build-host; deleted `text_test.cpp.o`/`quant_test.cpp.o`/`recipe_test.cpp.o` and rebuilt `CCACHE_DISABLE=1 cmake --build build-host -j8`, then re-gated. **PASS `a7870cf6c187f440`** on `9861fdf1` (build-host 32 772 ms, build-mac 155 910 ms `✓ build-mac`, smoke-mac `radiance-on-mac-ok`; evidence `/home/don/llms/research/harbor/.harbor/evidence/2027-01-01T12-31-53-913Z-radiance-mac-187-a7870cf6c187f440.json`). Final docs-tip re-gate digest recorded in the final answer / task Result.
- Shared `~/ai/src/radiance-mac` untouched; Mistral `:8020` untouched; Mac daily `:8000` restored via `~/ai/src/radiance-mac-135/scripts/mac/serve-mac-daily.sh 8000` (models=200 after each quiet window); eval parked with `pkill -STOP`/`-CONT`, not killed.
- Session incident: Mac rebooted at ~05:29 mid-session (uptime 7 min at 05:36), boot wrappers relaunched daily on `:8000`; new MLX/eval pids (646/651/797) reappeared at ~05:48 and were parked per window.

## 6. Caveats

- Both designs are bench-only scratch kernels appended to the repo `.metal`; the repo tree has no candidate kernels, so rerunning `bench187` on repo `.metal` skips them (as shown).
- `probe8` micro timings are from a single-warp latency test, not a full-kernel break-even; observed full-kernel ratios are the gate evidence.
- Quiet run-to-run reproducibility: two 9-rep runs on the same machine agreed within 0.001×; earlier pre/post-reboot contended runs omitted from the gate table.
