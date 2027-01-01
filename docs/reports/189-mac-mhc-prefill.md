# 189 — Mac prefill mhc family fast paths (`mhc_mix` WV4 split + `mhc_post_collapse_rmsnorm` 8-col vector)

**Status:** done — both guarded prefill paths landed on branch `night/189-mac-mhc-prefill` (base
`mac/metal` @ `9ea94749`, 184 merged; task card `720d41c1`). Row bench MET: mix **1.9957×**
weighted (12288 call **2.1431×**), pcn **1.1272×** weighted (12288 **1.1486×**, bit-identical
diff 0), fold **1.2373×** weighted (12288 **1.2780×**), pair family **1.2200×** (≥1.10× bar;
stretch 1.25× missed). Paired quiet engine A/B (`:8021`, spec ON, greedy 4, fresh `cache_n=0`):
130k **−2.128 %** (bar ≤ base −0.8 %), 64k **−2.040 %** (bar ≤ base −0.5 %), hashes recorded,
spec-ON HE/GSM quick check **4/4 and 8/8 both arms**. Code gate **PASS `02350c4e9f5825a4`** on
`aa538050` (docs-tip re-gate on final tip recorded in final answer). Pushed `fork
night/189-mac-mhc-prefill`; no merge.
**Date:** 2027-01-01 · **Size:** L.

## 1. What changed

- **`libr4d/r4d_ds41_attn.metal`** (+~350 lines, base metal sha256
  `5d1982a9b71d41a5874ff16c67b6b786d5f3cfbe5757de823dc831520c73d71d`, final sha256
  `9fee95590edca08bfceb4f64c33b6f026989169f129941fe9b76b04811d9d14a`):
  - `ds_mhc_mix_wv4` + `ds_mhc_mix_wv4_fin` (slice 188 WV4 split adapted to Metal): 128 threads
    = 4 waves per block, one 1024-column chunk of **4 rows** (R=4; R=8 prototype was 1.97× slower
    from register/occupancy pressure: 56 acc floats vs 28). Wave w owns dots `w, w+4, ...`; wave
    0 (`MIX % 4 == 0` for hc=4) also accumulates the sum of squares. `h` rows are shared across
    the 4 waves; `fn` is read once per 4 waves (7 loads/row/col vs r2 13). Dot accumulation uses
    explicit `fma()`; partials written `[row][dot][chunk]`; finish kernel (4 rows per TG, one warp
    each) sums chunks in order and runs the same scalar Sinkhorn arithmetic (`precise::exp`,
    same sequences as `ds_mix_fin_body`). hc=4 only.
  - `ds_mhc_post_collapse_norm_v` + `ds_bf8` helper: 128-thread 8-column vector kernel with
    `uint4` loads/stores for h/xi/out/x/w; `x` staged in 16 KiB threadgroup memory (n ≤ 8192)
    for both sum and norm passes; every thread also plays virtual lane `tid+128` so wave
    partials are waves w and w+4, folding into the **same 256-lane partition/order as the scalar
    `ds_mhc_post_collapse_norm`** (bit-identical). hc=4 only.
- **`libr4d/r4d_ds41_attn_metal.mm`** (+~70 lines):
  - New pipes `P_MIX_WV4`/`P_MIX_WV4_FIN`/`P_POSTN_V` (`ds_mhc_mix_wv4`, `ds_mhc_mix_wv4_fin`,
    `ds_mhc_post_collapse_norm_v`) in the core pipe table.
  - `mhc_prefill_mode()` env mask: unset / other = bits `1|2` (`3`, default both);
    `RADIANCE_MHC_PREFILL=0` both off (bit-identical baseline), `1` pcn vector only, `2` mix WV4
    only.
  - `mhc_mix_m`: WV4 path when `bit2 && hc==4 && rows>=128 && scratch_bytes >= wv_need` and WV4
    pipes present; grid `(chunks, ceil(rows/4))` × 128 then fin `(ceil(rows/4))` × 128.
    Scratch need `rows * chunks * (MIX+1) * 4` (chunks = ceil(width/1024)).
  - `mhc_post_collapse_norm_m` (fold n_t>=15 and plain n_t=9 paths): `pcn_vec_ok` predicate
    (`bit1 && hc==4 && rows>=128 && n%8==0 && n<=8192`, row strides multiple 8, slice byte
    offsets 16-byte aligned) selects `P_POSTN_V` ×128 else old `P_POSTN` ×256.
    Wide fold (`rows>8`) then takes WV4 when `bit2 && hc==4 && rows>=128` + scratch, else the
    existing `RADIANCE_MHC_WIDE_R2` r2 / part+fin chain unchanged.
  - `r4d_rad_mhc_mix_scratch`: returns `M * max(8, chunks) * (MIX+1) * 4` (chunks =
    `(hc*n + 1023)/1024`), so the existing hook covers WV4's per-chunk partial planes without a
    new size contract.
- **`tools/bench189.mm`** (new, ~24 kB): Mac clang++/Metal harness; loads one `.metal`, runs
  arms directly (2 warmups + 9 interleaved reps, median of per-arm dispatch sequence, one
  command buffer+wait per dispatch) on production shape n=5120 hc=4 iters=20 width=20480
  chunks=20 and rows `12288,7104,6144,2560,29,1`; prints ms, ratios, BF16 bitdiff and FP32
  maxabs/rel_l2/nonfinite, FNV-1a hashes, and the Mac-profile-weighted family totals
  (37 full fold + 40 band fold + 3 standalone mix + 1 plain pcn weight; full rows
  `10×12288 + 7104 + 29 + 15×1`, band rows `11×2560 + 29 + 15×1`).
- **Untouched:** decode small-row `ds_mhc_mix_qf` and `ds_pcn_mix_qfw`/`_qfs4`; generic HC 2..8
  mix/pcn kernels (both new kernels gate `hc == 4` so all other hc, odd/unaligned widths and
  rows<128 run the old kernels bit-identically); 175b split-pcn; no engine/config/yaml change;
  no non-MHC kernel touched.

## 2. Row bench (`tools/bench189.mm`, final source sha256 `06818b1884fc95311c504b70d3dabf43e23782e557d4b061e0df81906a07d067`)

Compiled on Mac (`clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation
bench189.mm -o bench189`); ran quiet (daily `:8000` up) on current metal (`189_base.metal`,
sha256 `5d1982…c73d71d`) and final candidate (`final.metal`, sha256 `9fee955…d14a`, identical to
the committed `libr4d/r4d_ds41_attn.metal`): outputs `~/m189/b189_base.out`,
`~/m189/b189_final.out`; device `Apple M5 Ultra`, reps=9.

Baseline self-check on base metal: all compare-arm ratios 1.0000 (pair 3188.074 ms, base).

### mhc_mix (standalone; base = `ds_mhc_mix_part` + `ds_mhc_mix_fin`; cand = `ds_mhc_mix_wv4` + `_fin`)

| rows | base ms | cand ms | ratio | pre/post/comb maxabs | pre/post/comb rel_l2 | nonfin |
|---:|---:|---:|---:|---|---|---|
| 12288 | 4.7026 | **2.1943** | **2.1431×** | 1.073e-6 / 4.113e-6 / 1.490e-6 | 3.655e-7 / 5.878e-7 / 4.308e-7 | 0 |
| 7104 | 2.8957 | **1.4298** | **2.0253×** | 1.013e-6 / 4.113e-6 / 1.371e-6 | 3.633e-7 / 5.935e-7 / 4.315e-7 | 0 |
| 6144 | 2.5647 | **1.2761** | **2.0098×** | 1.013e-6 / 4.113e-6 / 1.371e-6 | 3.640e-7 / 5.972e-7 / 4.308e-7 | 0 |
| 2560 | 1.3074 | **0.6854** | **1.9075×** | 1.013e-6 / 4.113e-6 / 1.371e-6 | 3.595e-7 / 5.956e-7 / 4.380e-7 | 0 |
| 29 | 0.4080 | 0.4080 | 1.000× (unchanged, rows<128) | — | — | — |
| 1 | qf 0.1922 | 0.1922 | 1.000× (decode qf unchanged) | — | — | — |

Word bitdiff @12288: pre `28 955 / 49 152`, post `26 748 / 49 152`, comb `176 580 / 196 608`
(FMA+association changes sum order; AMD's FMA-only diffs were smaller, here WV4 also reassociates
column chunks). Hash @12288 comb base `d1e3400973ca9e86` → cand `17e1c02a07444324`.
Weighted single-form mix family: base **53.213** → cand **26.664 ms = 1.9957×**.

### mhc_post_collapse_rmsnorm (plain; base = `ds_mhc_post_collapse_norm` ×256; cand = `_v` ×128)

| rows | base ms | cand ms | ratio | out/x/y bitdiff |
|---:|---:|---:|---:|---|
| 12288 | 1.8356 | **1.5982** | **1.1486×** | 0 / 0 / 0 (251 658 240 / 62 914 560 / 62 914 560 words) |
| 7104 | 1.1293 | **1.0046** | **1.1241×** | 0 / 0 / 0 (145 489 920 / 36 372 480 / 36 372 480) |
| 6144 | 1.0020 | **0.8919** | **1.1235×** | 0 / 0 / 0 (125 829 120 / 31 457 280 / 31 457 280) |
| 2560 | 0.5002 | **0.4592** | **1.0892×** | 0 / 0 / 0 (52 428 800 / 13 107 200 / 13 107 200) |
| 29 | 0.1639 | 0.1639 | 1.000× (unchanged) | — |
| 1 | 0.1660 | 0.1660 | 1.000× (unchanged) | — |

Bit-identical (`maxabs 0`, rel_l2 0, nonfin 0); hashes equal on every row (e.g. y hash @12288
`6349dec1bb6dd7d9` both). Weighted pcn family: base **22.140** → cand **19.641 ms = 1.1272×**.
(Mac vector gain is bigger than AMD's 1.0175× because the scalar Mac kernel reads `x` twice
through device memory; the vector kernel stages 16 KiB of x in threadgroup memory once.)

### mhc_post_collapse_rmsnorm_fold (wide prefill fold; base = pcn + r2; cand = pcn_v + wv4 + fin)

| rows | base ms | cand ms | ratio | fold out/x/y bitdiff | fold FMA pre/comb maxabs, rel_l2 |
|---:|---:|---:|---:|---|---|
| 12288 | 4.9212 | **3.8507** | **1.2780×** | 0 / 0 / 0 | 1.103e-6 / 3.636e-6, 3.719e-7 / 5.818e-7 |
| 7104 | 3.0466 | **2.4959** | **1.2206×** | 0 / 0 / 0 | 1.103e-6 / 3.636e-6, 3.769e-7 / 5.872e-7 |
| 6144 | 2.7164 | **2.2518** | **1.2063×** | 0 / 0 / 0 | 1.073e-6 / 3.636e-6, 3.782e-7 / 5.836e-7 |
| 2560 | 1.3949 | **1.2070** | **1.1557×** | 0 / 0 / 0 | 1.073e-6 / 2.861e-6, 3.830e-7 / 5.854e-7 |

All non-finite counts 0 across pre/post/comb/out/x/y; fold hashes differ from mix FMA only
(comb @12288 base `96f49572b2167ad6` → cand `1d30405da1914d64`); out/x/y are bit-identical to the
base fold (pcn vector diff 0). Weighted fold family: base **58.687** → cand **47.432 ms =
1.2373×**; CED band 21.772 → 19.705 = **1.1049×**.

### Acceptance summary

- At least one form ≥1.20×: **mix 1.9957×** weighted (2.1431× @12288), fold 1.2373× weighted; MET.
- Other measured forms ≥0.995×: pcn 1.1272×; rows 29/1 and decode qf unchanged 1.000×; MET.
- Pair family total ≥1.10×: base **3224.090 ms** → cand **2642.800 ms = 1.2200×**; MET (stretch
  ≥1.25× missed by 3 %; pcn alone <1.20×, stretch "both ≥1.20×" missed).
- Exactness: pcn **bitdiff 0 everywhere**; mix/fold FMA+association maxabs ≤4.113e-6, rel_l2
  ≤5.972e-7, **nonfinite 0**; `RADIANCE_MHC_PREFILL=0` restores the bit-identical baseline.

## 3. Why hc=4 guard / generic untouched

Both new kernels only handle `hc == 4`; `ds_mhc_mix` / `ds_mhc_mix_r2` and
`ds_mhc_post_collapse_norm` remain compiled and dispatched for all other shapes. Production
DeepSeek-V4.1-Flash is `hc=4`; the generic HC 2..8 path (including rec74 hc=8 mix exact case),
odd/unaligned widths and rows<128 are unchanged bit-for-bit by source/dispatch guards.

Design notes / rejected alternatives:
- R=8 rows per WV4 block (same math) measured slower (12288 split+fin **4.34 ms** vs R=4
  **2.19 ms**, probe) due to 56 accumulator floats + 6 fn weights per thread → low occupancy;
  R=4 halves accumulators (28) and keeps load reuse 7 loads/row/col vs r2's 13.
- Splitting only pcn vector alone would be 1.127× (not enough for ≥1.20×); mix + fold give the
  family bar.
- No change to `ds_pcn_mix_qf`/`ds_pcn_mix_qfw`/`ds_pcn_mix_qfs4` decode fold (175/175b) or
  `ds_mhc_mix_qf` rows≤16 path.

## 4. Paired quiet engine A/B (`:8021`, same slice binary, env off vs default on)

- Binary `~/ai/src/radiance-mac-189/build/bin/radiance` (final build), config `~/m189/ab189.yaml`
  = shared `~/ai/src/radiance-mac/deploy/mac/mac-daily.yaml` with `port: 8021` and
  `radiance-home: /Users/hlabs1/ai/src/radiance-mac-189/build/radiance_home`; spec ON, greedy 4,
  fresh `cache_n=0`, max-num-batched-tokens 12288, max-num-seqs 4; one fresh boot per arm
  sequentially (off arm `RADIANCE_MHC_PREFILL=0`, on arm unset default both). Prompt runner
  `~/m189/run189.py` (clone of 184's `run184.py`) on the same fresh 130 099- and 64 083-token
  prompts that 184 used; outputs `~/m189/ab189_off.out` / `ab189_on.out`, host copies in
  `/home/don/.hermes/cache/scratch/m189/`.
- **Quiet window:** one-daily-down global lease
  `/home/don/.hermes/cache/scratch/daily_window.lease` acquired; `night-one-up-guard.sh mac-slot`
  OK (AMD `:8010` healthy); Mac daily `:8000` held down by parking its two launchd stubs
  (`~/ai/tools/tensorfold-1.4.5/.../bin/tensorfold-dsv41` → `.park189`, and
  `~/ai/bin/tf-dash-proxy.py` → `.park189`) and stopping the running daily; no other engine
  running on Mac; both stubs renamed back after the arms, daily re-launched by `local.tensorfold`
  pinned wrapper (`serve-mac-daily.sh 8000`), `/v1/models` 200, smoke
  `Reply with exactly: back online.` → `back online.`; lease released; AMD `:8010` still UP.
  Shared `~/ai/src/radiance-mac` and Mistral `:8020` untouched; only `~/ai/src/radiance-mac-189`
  built/synced.

| prompt | arm | prompt_tokens | prompt_ms | prompt tok/s | delta vs base | content_md5 / content |
|---|---:|---:|---:|---:|---:|---|
| 130k (130150:0) | off `MHC_PREFILL=0` | 130 099 | 38 436.6 | 3 384.8 | — | `b4892c858d370a8376d9c5674ed8e573` / `Here are the remaining` |
| 130k | on default both | 130 099 | **37 618.7** | 3 458.4 | **−2.128 %** (bar ≤ base −0.8 % **MET**) | `c35d2b67749e460696c2afdfec9d1f40` / `Here are the key` |
| 64k (64150:15000) | off `MHC_PREFILL=0` | 64 083 | 18 014.9 | 3 557.2 | — | `757acf6a6c24448cfc3037589952e11d` / `Here is a continuation` |
| 64k | on default both | 64 083 | **17 647.3** | 3 631.3 | **−2.040 %** (bar ≤ base −0.5 % **MET**) | `757acf6a6c24448cfc3037589952e11d` / `Here is a continuation` |

`cache_n=0`, `predicted_n=4`, `draft_n=9` both prompts/arms. 64k content hash identical; 130k
md5 differs across arms (`Here are the key` vs `Here are the remaining`), matching the same
pre-existing spec-ON greedy boot drift recorded in 184 (base boot drift `b489…` vs `c35d…`
between two base-kernel boots); not kernel arithmetic (row bench records exact maxabs/rel_l2 and
pcn bitdiff 0). Off-arm env verified `RADIANCE_MHC_PREFILL=0` in `ps eww`; on-arm env unset.

### Spec-ON quality quick check (same arm boots, greedy)

`llm_benchmarks/.venv/bin/python scripts/gen_gsm8k_eval.py --host 192.168.1.165 --port 8021
--limit 8 --max-tokens 256` and `gen_humaneval_eval.py --limit 4 --max-tokens 512`
(outputs `/home/don/.hermes/cache/scratch/m189/quality/`):

- GSM8K: off **8/8** (acc 1.0), on **8/8** (acc 1.0); details records 7/8 identical, 1/8 pred
  differs but both pass (spec-ON greedy drift + tiny FMA rounding).
- HumanEval: off **4/4** (pass@1 1.0), on **4/4** (pass@1 1.0); details records **4/4 identical**
  (same raw_head/code_len/pass).
- Both arms consistent with base (100 % pass rates held); FMA mix hash drift recorded above.

## 5. kbench floors (final Mac build)

`~/ai/src/radiance-mac-189/build/bin/rad-kbench --home build/radiance_home --kernels
libr4d,libref --fixture <rkb> --all-rows`, output `~/m189/kbfloors189.out`; fixtures
`~/m93b/`, `~/m97/`, `~/m149/base/data/kbench_rows/`:

`rec93b_prefill` **16/16** (1.886e-2); `rec97_nax_i8` **4/4** (1.886e-2); `rows_ggml` **22/22**
(1.824e-6); `rec78` **40/40** (4.418e-5); `rec91c_attn_m3` **56/56** (1.404e-4);
`rec91c_attn` **144/144** (4.236e-4); `rec74 --all-rows` **29/30** (pre-existing `mhc_mix hc=8`
exact miss 9.284e-08, same as base/184); `rec74 --op index` **10/10 exact 0.0**;
`rec113_dec256` **8/8** (1.652e-5); `rec116_slots` **8/8** (7.785e-5); `rec121_attn_dec` **8/8**
(5.307e-5); `rec138_pcn_hc3` **4/4** (8.075e-8); `rec140_attn_dec` **12/12** (5.307e-5);
`rec141_fuse` **14/14** (1.952e-4). All counts/levels match base floors (184's list);
`rec138_pcn_hc3` hc=3 passes unchanged proving generic path untouched; kbench fixtures have
M≤65 so they do not reach the rows≥128 prefill band (row bench + engine A/B cover it).

Plugin proof (Mac `build/radiance_home/kernels/libr4d.so`): `strings` contains
`ds_mhc_mix_wv4`, `ds_mhc_mix_wv4_fin`, `ds_mhc_post_collapse_norm_v`, and
`RADIANCE_MHC_PREFILL` (also the embedded MSL kernel signatures for all three).

## 6. Tests / gate / push

- Mac snapshot build `MAC_SRC=ai/src/radiance-mac-189 scripts/mac/mac-build.sh`: full build and
  incremental rebuild OK; `build/radiance_home/kernels/libr4d.so` linked (`49 % Built target
  libr4d`, later `78 % Built target radiance`); shared `~/ai/src/radiance-mac` not touched.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun …/cli.ts gate radiance-mac-189 --repo "$PWD"`:
  first run FAIL on stale ccache `__FILE__` test objects only (`text_test`, `quant_test`,
  `recipe_test`); rebuilt those 3 `.o` with `CCACHE_DISABLE=1 cmake --build build-host -j8` (no
  test edits), re-gate **PASS digest `02350c4e9f5825a4`** on code commit `aa538050`
  (build-host 32.5 s / 198 tests; build-mac 5.6 s; smoke-mac `radiance-on-mac-ok`; evidence
  `/home/don/llms/research/harbor/.harbor/evidence/2027-01-01T16-14-48-891Z-radiance-mac-189-02350c4e9f5825a4.json`);
  docs-only follow-up final tip re-gated, digest recorded in final answer.
- Fork push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u
  fork night/189-mac-mhc-prefill`; verified `git ls-remote fork refs/heads/night/189-mac-mhc-prefill`
  == HEAD; no merge.

## 7. Caveats / risks

- `mhc_mix` WV4 is **not bit-identical** (FMA + chunk association): maxabs ≤4.113e-6, rel_l2
  ≤5.972e-7, nonfinite 0; 130k content md5 drifts like pre-existing spec-ON greedy base boots;
  HE 4/4 raw records identical, GSM 8/8 held with 7/8 predictions identical. `RADIANCE_MHC_PREFILL=0`
  restores bit-identical baseline.
- Engine A/B is one boot per arm sequentially, quiet (Mac daily held down; no other engine); Mac
  boot-to-boot variance ~±1 % is possible; margins −2.13 % / −2.04 % are ~2× the −0.8 %/−0.5 %
  bars and consistent with pair-family 1.22× on ~10 % MHC share (≈ −2 % prompt).
- Stretch **pair family ≥1.25× missed** (1.2200×; pcn vector 1.127× cannot lift it); pcn vector
  alone is 1.127×; ≥1.20× form bar met by mix (1.996×) and fold family (1.237×).
- The hc=4-only guard leaves potential gains for hc=2/3 models unclaimed; generic HC 2..8
  correctness kept untouched. `ds_mhc_mix_wv4` R=4 requires scratch `max(8, chunks)` planes
  (`r4d_rad_mhc_mix_scratch` updated); direct callers that pass a smaller scratch fall back to the
  r2/split paths unchanged.
- Kbench fixtures do not exercise rows≥128; row bench (`~/m189`) and engine A/B are the
  evidence for the fast paths. No full 164 HE / 200 GSM spec-ON suites; quick 4/8 subset run.
- No merge until review.
