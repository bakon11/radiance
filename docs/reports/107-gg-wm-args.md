# 107 — locate the 2.14 prefill loss II: `gg_wm` launch args/strides, A′ (2.13) vs C (2.14)

**Status:** complete — the launch args are **identical** for every shared key; the first concrete
difference is **`M`**: 2.14's `ced_split_gate` adds `!batch->n_checkpoints`
(`arch/deepseek41/deepseek41.cpp:3357`), so the second 6 144-token prefill chunk (ending at the
12 288 checkpoint boundary, `n_checkpoints=1`) is refused the CED split and runs all 40 layers
over 6 144 rows where 2.13 splits it (21 layers×6 144 + 20 layers×2 560). C launches the band
kernels at full width (`q5_K` dense **M 6 144**, grid 128×5; `iq3_xxs` MoE **M 36 864**, grid
864×18) which A′ never does. Per-key `MT/MOE/ODD/f32out/N/K/x_ld/w_ld/grid/thr/lds` are identical;
call counts are equal; row-work is **+11.47 %** overall (band layers +42.4 % ×1 chunk). That
explains the +30–35 % q5_K/iq3 per-call ratios and the ~+11 %/call floor in 105/106. Hypothesis
for 108: allow the split on checkpoint-bearing chunks again. Gate `c472a59fc7d43914` PASS, ctest
24/24, both hashes exact, daily `:8010` restored + watchdog active; no merge.

**Size:** M · **Base:** `night/106-2140-prefill-fix` (`36017731`) · **Branch:** `night/107-gg-wm-args`

## 1. Log patch (`libr4d/r4d_ds41_ggml.hip`, host-only)

`RADIANCE_GG_LOG=1` (default off, no behaviour change) adds a host-only helper `gg_wm_log` and a
call in `gg_launch_wm_t` right after `lds` is computed (same insertion point in 2.13 and 2.14):

```cpp
template <int T, int MT = T == GG_IQ1_S ? 4 : 3>
int gg_launch_wm_t(bool moe, bool f32out, RadStream s, const GgTiledArgs& A, dim3 grid) {
    const unsigned lds = gg_wm_lds<T>(16 * MT);
    gg_wm_log(T, MT, moe, A.K % (2 * kWmS) != 0, f32out, A, grid, lds);
```

- One line per distinct key (`T`, `MT`, `MOE`, `ODD`, `f32out`, `M`, `N`, `K`, `x_ld`, `w_ld`,
  `grid`, `thr=256`, `lds`, plus first-occurrence pointers `w/wtab/x/y`, `w_es`, `y_ld`):
  `gg_wm#<id> T=q5_K(1) MT=3 MOE=0 ODD=0 f32out=0 M=2560 N=1280 K=5120 x_ld=5120 w_ld=3520
  grid=54x5 thr=256 lds=27648 w=0x… wtab=(nil) x=0x… y=0x… w_es=0 y_ld=1280`.
  The dedupe key is the fields only (not pointers), so the log stays small (61/68 lines per arm).
- Counts: `gg_wm_n#<id> n=<count>` is emitted on every call (the engine leaves by `std::_Exit`, so
  no static destructor runs); the last value is the call count. 6 456 (A′) / 6 448 (C) `gg_wm`
  launches in the 22k prompt, all counted.
- Commits: `e003e65c` on 107; the 2.13 twin (`night/107-twin-213`, branch from
  `night/100-indexer-block-skip` `7cf46f12`, cherry-pick of the same log with manual conflict
  resolution for the 2.14 host-side TU split) is `28a73c71`. Device code untouched.

## 2. Build, gate, host tests

Harbor recipe `radiance-1214-hip` (configure + `cmake --build build -j8`, gfx1201), 107 tip
`e003e65c`:

```json
{ "verdict": "pass", "status": "passed", "recipe": "radiance-1214-hip",
  "steps": [ { "id": "configure", "exit": 0, "ms": 499, "status": "passed" },
             { "id": "build", "exit": 0, "ms": 190099, "status": "passed" } ],
  "digest": "c472a59fc7d43914" }
```

Evidence `2026-12-29T06-13-37-742Z-radiance-1214-hip-c472a59fc7d43914.json`. ctest
`--test-dir build -R 'ref_test|arch_test|deepseek41_test|engine_e2e_test'`:

```text
100% tests passed, 0 tests failed out of 24
Total Test time (real) = 29.26 sec
```

Twin 2.13 + log built the same way (`build/bin/radiance` `7ae8bac5b297233d…`; 107 binary
`906a752df676e291…`).

## 3. Window on `:8011` (`a-b-107/run_all107.sh`, `window.log`)

Harness note: shared `a5-exp/boot-arm.sh` + `arm-payload.sh` gained an optional `GG_LOG` argument
that adds `RADIANCE_GG_LOG=1` to the arm env (empty default, no behaviour change for other
callers). Window `:8011`:

Daily `:8010` down inside the wrapper, restored after (`restore-daily`: health ok, answers PASS,
`CURRENT` unchanged, watchdog timer active+enabled). Both arms: `arm-exact.yaml` (spec-OFF,
6 144 chunk, `RADIANCE_DS41_CED=1`), `RADIANCE_GG_LOG=1` (A′/C), graceful single `kill -TERM`
so the engine exits normally, 22k fixed prompt (`probe22k.py`, 19 213 tok, `cached: 0`).
Two full runs (run 2 is the counts run; run 1 identical):

| arm | binary | 22k `prompt_ms` run2 (run1) | vs A′ | `req_sha256` | `text_sha256` |
|---|---|---:|---:|---|---|
| A′ 2.13+log | twin `7ae8bac5…` | **4 108.0** (4 102.4) | — | `df50bee4…` | `ff4bad565851cbeb…` |
| C 107+log | 107 `906a752d…` | **4 416.3** (4 414.0) | **+7.51 %** | identical | identical |

Layout lines (same run, `grep` of arm logs; identical to 105/106):

| layout | A′ (2.13) | C (2.14) |
|---|---|---|
| activation arena | **4.13 GiB**/card (4.02 device + 120 MiB scratch) | **3.20 GiB**/card (3.09 + 120 MiB) |
| prefill ring | two ~477 MiB buffers/rank, weights pool 25 400→24 100 MiB | **skipped** (`--prefill-staging off`) |
| `weights by tier` | VRAM **22.85 GiB**, host pool **14.89 GiB** | VRAM **23.78 GiB**, host **13.96 GiB** |
| `device allocations` | 12 totalling 110.68 GiB, 105.74 GiB in the two pools | same 12 / 110.68 GiB, 109.43 GiB in pools |

## 4. Per-key launch diff (A′ vs C)

`a-b-107/key-diff.txt` (parsed from `A-gg.txt` / `C-gg.txt`). For every key present in both arms,
all launch parameters are **identical**: `MT`, `MOE`, `ODD`, `f32out`, `N`, `K`, `x_ld`, `w_ld`,
`grid`, `thr=256`, `lds`. Example (regressed family):

| key | A′ launches (M: calls) | C launches (M: calls) | shared params |
|---|---|---|---|
| `q5_K` dense N1280 K5120 | 2560: **156**; 768: 52 | 2560: **104**; **6144: 52**; 768: 52 | MT=3 ODD=0 f32=0 x_ld=5120 w_ld=3520 grid 54x5→128x5 lds=27648 |
| `q5_K` dense N1024 K4096 | 2560: 312; 768: 104 | 2560: 208; **6144: 104**; 768: 104 | MT=3 f32=0 x_ld=8192 w_ld=2816 grid 54x4→128x4 lds=27648 |
| `q5_K` dense N512/5120x2048/8192x1280 | 2560: 156; 768: 52 each | 2560: 104; **6144: 52**; 768: 52 each | identical (grid 128×N/256 at M=6144) |
| `iq3_xxs` MoE N4608 K5120 | 15360: **48**; 4608: 16 | 15360: **32**; **36864: 16**; 4608: 16 | MT=3 MOE=1 ODD=0 x_ld=5120 w_ld=1960 grid 416x18→864x18 lds=30208 |
| `iq3_xxs` MoE N5120 K2304 | 15360: 48; 4608: 16 | 15360: 32; **36864: 16**; 4608: 16 | MT=3 MOE=1 x_ld=2304 w_ld=882 grid 416x20→864x20 lds=30208 |

Same call count per key family (q5_K 208/shape both; iq3 64/shape both; all `gg_wm` launches
6 456 vs 6 448, −0.12 %), but one 6 144-token chunk's band layers moved from `M=2560` to
`M=6144` (C) / `T=15360` to `T=36864` (iq3 MoE). Other families follow the same shift: `q6_K`
M2560 counts 84→56 and M6144 252→276 (N1280; 480→536 on N1024 K4096); `q8_0` M2560 63→42 and
M6144 54→75; `iq2_xxs` MoE M15360 192→128 and M36864 240→304. The 768 chunk (`M=768`) is
unsplit in both arms (gate refuses: `R0c=0 < band_rows`), so its counts are identical.

Pointer placement (`w/wtab/x/y` are the only differing fields):
- `w` pointers are at the same alignment class in both arms (mod 4096 ∈ {0, 0x40, 0xc0, 0x400,
  0x600}); absolute VAs differ with allocation base. Weights sit in the weights pool
  (A′ 24 100 MiB region, C 24.47 GiB budget), `x/y` in the activation arena.
- `x`/`y` pointers are shifted **+0x200 (512 B) mod 4096**: A′ mod 4096 ∈ {0x0, 0x800}, C ∈
  {0x200, 0xa00}. All are still 16-byte aligned (`x_al=1`) and `x_ld`/`w_ld` are identical, so
  this is the smaller 2.14 arena buffer plan, not a stride/alignment defect.

## 5. First concrete difference and root cause

**The first differing launch parameter is `M`** (and the grid it feeds): C issues `q5_K` dense at
`M=6144` grid `128x5` and `iq3_xxs` MoE at `T=36864` grid `864x18`; A′ never does (it tops out at
`M=2560` grid `54x5` and `T=15360` grid `416x18` for the 6 144-token chunks). Nothing else in the
launch changes.

Root cause is the CED split gate, not the kernel launch:

- 2.13 `ced_split_gate` (`7cf46f12:arch/deepseek41/deepseek41.cpp:3327`) has no checkpoint clause
  and splits **all three** 6 144-token chunks: pass 0 (layers 0..20) over 6 144 rows, pass 1
  (layers 20..39) over the 2 560-row band. Per layer-rows per chunk: 21×6 144 + 20×2 560 =
  180 224.
- 2.14 `ced_split_gate` (`arch/deepseek41/deepseek41.cpp:3357`) adds `!batch->n_checkpoints`
  (plus `phase`, `n_bidi`, `score_only`, `control_vector`). Chunk 1 ends at token 12 287 (the
  12 288 checkpoint boundary, `checkpoint-interval: 12288`), so `n_checkpoints=1` and the gate
  returns false: that chunk runs a single pass with **all 40 layers over 6 144 rows** = 245 760
  layer-rows. Log order confirms chunk 0 is split, chunk 1 is the full-width one (first `q5_K`
  M=6144 / `iq3` M=36864 keys appear after chunk 0's band keys), chunk 2 is split again.
- Row-work A′: 3×180 224 + 40×768 = 571 392; C: 2×180 224 + 245 760 + 40×768 = 636 928 →
  **+65 536 layer-rows = +11.47 %**. Band layers (20..39, the `q5_K` dense and `iq3_xxs` MoE
  tensors) do 2×2 560 + 6 144 + 768 = 12 032 rows vs 3×2 560 + 768 = 8 448 in A′ →
  **+42.4 %** rows/call on those layers.

That predicts exactly what 105/106 measured without touching the kernel:
- `q5_K` dense +30–35 %/call and `iq3_xxs` MoE +30 %/call: same call count, +42 % rows/call
  (the larger M=6 144 grid is more efficient per row, so +42 % rows costs ~+30–33 % time);
- ~+11 %/call floor on every unchanged layer kernel (`all_reduce`, `mhc_*`, `attn_sparse_sink`,
  `swiglu`, `moe_gather`): all 19 band layers' ops process +42 % rows in one chunk, +11.47 %
  total layer-rows; encoder layers are unchanged;
- identical SASS, clocks, step log (6 144×3 + 768 + 13 at step level) and layout: the step
  schedule *is* identical, but the CED split inside step 1 is not.

## 6. Hypothesis for 108 (fix)

The 2.14 gate refuses the CED split on the checkpoint-bearing chunk. In 2.13 the same chunk was
split and the run was bit-exact (`text_sha256 ff4bad565851cbeb…`); the checkpoint lives at the
chunk's last token (state after token 12 287), so the split only changes which layer computes the
band's tail rows, not the snapshot content — unless the snapshot copy is issued between the two
passes, which is presumably why 2.14 added `!batch->n_checkpoints`. 108 should either:

1. drop `!batch->n_checkpoints` from `ced_split_gate` (line 3357) and verify checkpoint /
   prefix-resume paths (the checkpoint is the chunk's last token; pass 1 writes the band's tail
   including that token before the engine snapshots), or
2. if the snapshot is issued mid-split, issue it after pass 1 (or exclude only the specific
   mid-chunk `ckpt_cut` case), so only chunks with `ckpt_cut` refuse the split.

Cheap confirmation before touching code: run C with `--checkpoint-interval` raised past the
prompt (or 0/disabled) — the third 6 144 chunk should then split like 2.13 and the 22k time should
fall from 4 416 to ~4 10x ms. Acceptance for 108: 22k spec-OFF ≤ ~4 250 ms with
`ff4bad56…`/`df50bee4…` unchanged both prompts (22k+130k), `ctest` including checkpoint tests,
gate PASS. Keep everything else from 2.14 (indexer, decode).

## Artifacts — `/home/don/llms/models/research/radiance/a-b-107/`

`run_all107.sh`, `window.log` (run2), `run1-window.log`; `A-22k.json` `C-22k.json`
(`run1-*` copies), `A-gg.txt` `C-gg.txt` (+`run1-*`), `key-diff.txt`, `A-layout.txt`
`C-layout.txt`, `arm-gA.log` `arm-gC.log` (`run1-*` copies), `gA-health.txt` `gC-health.txt`,
`arm-exact.yaml`, `probe22k.py`, `ctest.txt`, `gate.log`, `gate2.log`, `twin-build.log`
`twin-build2.log`. Twin worktree: `night/107-twin-213` (`28a73c71`).
