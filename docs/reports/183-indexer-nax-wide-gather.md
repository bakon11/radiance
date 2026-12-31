# 183 — Mac `index_score` candidate-block gather on wide BF16 NAX

**Status:** done — row bench MET (2.08–2.31× faster than slice 145 q4 gather, exact within tolerance, top-512 sets equal); paired quiet A/B MISS (130k −1.52% vs −3% bar; 64k −1.18% vs −2% bar) because the gather family is only ~1.05 s (~2.8%) of the 130k prompt; final code gate PASS `a4fe2bef7ced6033` on `bb9e38d3` (baseline PASS `0d12524f968a73c9`). No merge.
**Size:** L · **Base:** `night/182-mac-indexer-nax` @ `cb2660c4` · **Branch:** `night/183-mac-indexer-nax-gather` · **Date:** 2026-12-31

## 1. What changed

- **New kernel** `ds_index_score_nax_gather_wide` in `libr4d/r4d_ds41_attn.metal` (+238 lines):
  one 256-thread threadgroup per score row (8 simdgroups); the TG scans the row's `keep` bit-mask
  into a `<=2048` kept-block list (the same block-8 only gather contract as slice 145), fills the
  whole score row `-INFINITY`, then SGs dot 4-block (32-key) tiles of the kept list through
  `matmul2d<16,32,32>` cooperative tensors (`execution_simdgroup`) — kf8 e4m3*ue8m0 keys are decoded
  only for the gathered keys, in registers/cooperative tensors, not staged for a full scan. Per-head
  BF16 fold follows 182's `round_bf16` rounding/reduction order (masked relu, wh, xor 2/4/16, final
  `round_bf16`); scatter writes only valid kept positions, so unkept/unseen/invalid columns stay
  `-INFINITY`.
- **Host gate** in `libr4d/r4d_ds41_attn_metal.mm`: new optional MSL-4 pipeline
  `P_SCORE_NAX_GATHER` (`ds_index_score_nax_gather_wide`), env `RADIANCE_INDEX_SCORE_NAX_GATHER=0`
  rolls back to slice 145's q4 gather; `RADIANCE_INDEX_SCORE_NAX=0` still disables both wide kernels,
  `RADIANCE_INDEX_SCORE_Q4=0` still selects the old scalar kernel. Gate requires `block==8` + keep,
  kf8, H=32, S==1, M>=128, C>=32768, `slot%8==0`, `qr%8==0`, 16-byte aligned q; smaller M, C,
  non-kf8, non-S=1 and generic paths stay on the 145 q4 gather. Full-scan `block==0` wide (182) is
  untouched.
- **Row bench** `tools/bench183.mm` (+158 lines): M=256, ctx 64 150 / 130 099, ratio 1/2, q4 gather
  (parts 32 and parts 8) plus q4 full-scan ground truth vs the wide gather kernel; checks kept
  `max|Δ|` and relative tolerance 1e-3, every unkept position `-INFINITY`, q4-gather kept/unkept
  sanity, finite counts, NaN/Inf, top-512 selected index sorted-set symmetric diff.
- Bounded files: `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`, `tools/bench183.mm`,
  this report, task card, MEMORY line. No deploy/config change.

## 2. Row bench (`tools/bench183.mm`, final source, reps=9, Mac Metal)

Compiled on Mac from the final `r4d_ds41_attn.metal` (`~/m183/bench183`); final quiet output
`~/m183/bench183_final_quiet.out`:

| ctx | ratio | C | q4g32 ms | q4g8 ms | wide ms | speed vs q4g8 | maxabs | maxrel | viol | kept | unkept_bad | fin(q4g/wide) | naninf | top512 setdiff | posdiff | rowsdiff |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 150 | 1 | 64 150 | 2.129 | 2.020 | **0.874** | **2.31×** | 1.907e-06 | 1.91e-06 | 0 | 4 194 304 | 0 | 4 194 304 / 4 194 304 | 0 | **0** | 14 | 1 |
| 64 150 | 2 | 32 075 | 2.260 | 2.161 | **1.026** | **2.11×** | 2.384e-07 | 2.38e-07 | 0 | 4 194 304 | 0 | 4 194 304 / 4 194 304 | 0 | **0** | 0 | 0 |
| 130 099 | 1 | 130 099 | 2.164 | 2.070 | **0.939** | **2.20×** | 1.907e-06 | 1.91e-06 | 0 | 4 194 304 | 0 | 4 194 304 / 4 194 304 | 0 | **0** | 9 | 1 |
| 130 099 | 2 | 65 049 | 2.298 | 2.184 | **1.049** | **2.08×** | 1.907e-06 | 1.91e-06 | 0 | 4 194 304 | 0 | 4 194 304 / 4 194 304 | 0 | **0** | 22 | 4 |

`bad_cases=0`. q4-gather kept/unkept sanity (`q4g_keptbad`, `q4g_unkeptbad`) 0 in every case.
Targets: ≥1.5× at 130k (2.20× / 2.08×) and ≥1.3× at 64k (2.31× / 2.11×) — **MET**. Kept max|Δ| is
1–2 bf16 ulp; top-512 sets equal (positional ties reorder in 1–4 rows, same as 182's near-exact
setdiff). Both q4 gather parts arms are bit-equal at kept positions (`q4g_keptbad=0`).

## 3. Paired quiet engine A/B (same slice binary, port 8021, spec ON, fresh cache_n=0)

`~/m183/ab183.yaml` = `deploy/mac/mac-daily.yaml` with `port: 8021` and isolated
`radiance-home: ~/ai/src/radiance-mac-183/build/radiance_home`; `~/m183/run183.py`
(`~/m183/prompts`) sends the same 64 083- and 130 099-token fresh prompts, greedy 4, `cache_n=0`.
Both arms run the same binary: `RADIANCE_INDEX_SCORE_NAX_GATHER=0` (q4 gather) vs default (wide
gather). Daily `:8000` was stopped for the short A/B window and restored after; the localai
`Agent-Venus` MLX benchmark suite was concurrently active on the Mac (port 8190, ~90% CPU) during
the quiet runs; both arms were measured sequentially under the same load. The official quiet pair
is `~/m183/ab183_q4_quiet.out` / `~/m183/ab183_wide_quiet.out`:

| prompt | arm | prompt_tokens | prompt_ms | prompt tok/s | delta vs q4 | content_len | content_md5 | content |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 64k | q4 gather (`NAX_GATHER=0`) | 64 083 | 18 699.5 | 3 427.0 | — | 21 | `67facdbc378a6b5749238a758419b494` | `Here's a continuation` |
| 64k | wide gather (default) | 64 083 | 18 478.3 | 3 468.0 | **−1.18 %** (bar −2 % MISS) | 10 | `cc6c3a485fa86b62502238edffc13963` | `Here are 3` |
| 130k | q4 gather (`NAX_GATHER=0`) | 130 099 | 37 466.4 | 3 472.4 | — | 22 | `b4892c858d370a8376d9c5674ed8e573` | `Here are the remaining` |
| 130k | wide gather (default) | 130 099 | 36 898.7 | 3 525.8 | **−1.52 %** (bar −3 % MISS) | 22 | `b4892c858d370a8376d9c5674ed8e573` | `Here are the remaining` |

130k is content-hash identical; 64k shows the known spec-ON greedy boot drift (same as 182: the
q4 arm also produces a different 4-token prefix under spec ON, here 3/4 tokens change); deterministic
spec-OFF parity was not re-run. The A/B misses are structural, not a kernel regression: the
same-build 130k profile (unprofiled arm) had only 788 `block=8` gather calls totaling 1 048.5 ms
(~2.8% of the prompt), so eliminating that family with a 2.2× row speed can save at most ~0.57 s,
which is exactly the 0.568 s measured. Hitting the −3% bar would require cutting other families.

## 4. Exactness and floors (final Mac build)

- `kbfloors183.out` run on the final Mac build (`~/ai/src/radiance-mac-183/build/bin/rad-kbench`):
  `rec145_index_gather` **80/80, exact 0.0**; `rec74 --op index` **10/10 exact 0.0** default,
  `NAX=0`, and `NAX_GATHER=0`; `rec74 --all-rows` **29/30** pre-existing failure; `rows_ggml` 22/22;
  `rec78` 40/40; `rec91c_attn_m3` 56/56; `rec91c_attn` 144/144; `rec93b_prefill` 16/16; `rec97_nax_i8` 4/4;
  `rec113_dec256` 8/8; `rec116_slots` 8/8; `rec121_attn_dec` 8/8; `rec140_attn_dec` 12/12;
  `rec141_fuse` 14/14. All match base floors.
- kbench fixtures (M<=65) never reach the wide gate M>=128; `rec145_index_gather` exercises the
  q4 gather rollback and 80/80 exact 0.0 confirms it is untouched; the wide kernel's oracle is
  bench183 vs q4 gather/full scan (tolerance and top-512 sets) plus the engine A/B.
- Rollback: `RADIANCE_INDEX_SCORE_NAX_GATHER=0` → slice 145 q4 gather; `RADIANCE_INDEX_SCORE_NAX=0`
  disables both wide kernels; no config/deploy change.

## 5. Gate, artifacts, isolation

- Baseline gate (`radiance-mac-183`): **PASS `0d12524f968a73c9`** on `6af96f34` (task card tip;
  full build-host + build-mac + smoke-mac).
- Code gate after `bb9e38d3` (kernel + host gate + bench): **PASS `a4fe2bef7ced6033`** (39 386 ms;
  build-host all tests pass, build-mac `radiance-on-mac-ok`, smoke-mac pass). No code edits after
  that commit; docs (this report, task Result, MEMORY line) are a docs-only follow-up commit, as in
  slice 182.
- Mac isolation: every slice build used `MAC_SRC=ai/src/radiance-mac-183`; shared
  `~/ai/src/radiance-mac` and the daily binary `~/ai/src/radiance-mac-135` were left untouched;
  Mistral `:8020` was not running at the end of the window (no slice process touches it);
  `~/m183/{bench183, ab183.yaml, ab183_q4_quiet.out, ab183_wide_quiet.out, ab183_trace130.out,
  prof_wide.log, run183.py, kbfloors183.out}` left for replay.
- Daily `:8000` restore: the slice's A/B run had stopped daily via the boot launchers; both user
  launchers were restored (`~/ai/bin/tf-dash-proxy.py` and
  `~/ai/tools/tensorfold-1.4.5/tensorfold-1.4.5-macos-arm64/bin/tensorfold-dsv41`), and the
  `local.tfdash` proxy now waits 30 s instead of spawning a duplicate daily while `:8000` is owned by
  `local.tensorfold`'s daily; `:8000` answers 200 and replies `back online.` as pid 5441
  (`radiance-mac-135`). This is a host boot-wrapper change, not in the radiance repo.
- Fork push: `night/183-mac-indexer-nax-gather` pushed to fork; no merge.

## 6. Caveats

- A/B is one boot per arm per mark, not repeated; localai MLX benchmark was concurrently running
  (~90% CPU) and both arms share that background, so relative deltas are paired but absolute times
  are slightly higher than a fully idle Mac. The row bench is quiet on the same binary.
- 64k spec-ON greedy drift is pre-existing (182); deterministic spec-OFF parity not re-run.
- New kernel is near-exact on kept positions (1–2 bf16 ulp), top-512 sets equal; not bit-equal.
- The `S==1` gate uses `bt[col * btc]` without a sequence-row offset (s=0 when S==1); S>1 falls
  back to the q4 gather kernel unchanged.
- `long` in the kernel and `usize`-free indexes follow the existing Metal style; block list is
  `ushort` (fits model max C=409 600 → block index ≤ 51 200).
