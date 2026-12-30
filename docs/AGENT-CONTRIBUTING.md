# AGENTS — contributing to the Metal backend (`main`)

You are an agent (human: you are welcome too) changing the **Metal backend of Radiance**.
`main` runs DeepSeek‑V4.1‑Flash 1214 (iq2xxs/iq3xxs `.rad`, vision tower, DSpark drafter) and
Mistral 5 Nano (see [`docs/MISTRAL-METAL.md`](MISTRAL-METAL.md)) on one Apple Silicon Mac —
`libr4d` Metal rows, `libref` host fallback, `spechub` speculative rows.
Run/build basics live in [`docs/MAC-METAL.md`](MAC-METAL.md); this file is the contract for
**how a change lands**, and the map from a hot profile family to the file that owns it.

Current state: [`docs/plans/rc2-roadmap.md`](plans/rc2-roadmap.md) (RC2 outcome + named next
levers), `docs/reports/NNN-*.md` (per-slice evidence), `tasks/NNN-*.md` (slice contracts).

---

## 0. Rules that make a slice landable

1. **Correctness first, speed second.** Every default-on lever is bit-reproducible or states its
   tolerance (e.g. `rel_l2 ≤ 3e-4` on a half-staged f32 row), and is **env-rollbackable** (one
   `RADIANCE_*` flag, read once, restores the previous kernel verbatim). A rollback that cannot be
   baked into a single env var does not ship default-on.
2. **One lever per slice.** One op family, one commit of code, one report. No drive-by edits.
   No special-casing by machine, prompt, or context length — the row must be the right row for its
   shape bands on any Metal Mac.
3. **Measure on this branch, quote both arms.** Baseline and lever on the same binary, the same
   window, the same prompt (fresh prefix cache). "−26 %" without the ms values, the shape (M, N, K)
   and the call count is not a result.
4. **A miss is a valid outcome.** If the row bench or the serve A/B fails the bar, say so in the
   report, keep the flag opt-in (or no-op), and land the correctness evidence anyway. Never
   massage a number; never quote the profiled number as the unprofiled one.
5. **One serving process at a time on the Mac.** `:8000` is the daily; a bench/test uses `:8020`
   and the daily must be **down** for the whole window, restored + smoke-tested after
   (`curl :8000/v1/models` → 200; ask for "back online."). Before a bench, look for leftovers:
   a stuck `./benchNNN` or second `radiance` process silently costs ~20 % of the machine
   (`ps -axo pid,etime,%cpu,command | grep -E 'bench|bin/radiance'`).
6. **Rebase before you edit.** `git fetch && git rebase fork/main`. On conflict, abort and
   note it in the report — do not smuggle someone else's fix into your slice.
7. **Never merge your own branch.** Push `night/<NNN>-<slug>` to `fork` (github.com/bakon11/radiance —
   the main repo; `mirror` = codeberg.org/bakon/radiance, `origin` = StillDeadcode upstream), leave the
   merge to the integrator. `main` is the only branch the daily is built from.

---

## 1. Layout — what to read before editing

| path | what it owns |
|---|---|
| `libr4d/r4d_ds41_attn.metal`, `r4d_ds41_attn_metal.mm` | sparse attention: sink fold, wide band (`lf8_ws`), `index_score` gather, decode SGMM rows |
| `libr4d/r4d_ds41_dense.metal`, `r4d_ds41_dense_metal.mm` | dense GEMMs: `gemm_nt_ggml` (q128/int8/ggml), `gemm_nt_f32` (router / compressor), `gg_gemm_m` bands (`M≤6` shared-weight, `7..63` row-chunk, `≥64` bucket) |
| `libr4d/r4d_ds41_ggml.metal`, `_ggml_dec.metal`, `_ggml_fuse.metal`, `_ggml_i8.metal`, `r4d_ds41_ggml_metal.mm`, `r4d_ds41_ggml_metal_rows.cpp` | ggml-family prefill / decode / fused / int8 rows and their band registry |
| `libr4d/r4d_ds41_moe.metal`, `r4d_ds41_moe_metal.mm` | MoE (`moe_gemm_ggml`, q128 / MXFP4 / FP8 decode bands, slot-list grids) |
| `libr4d/r4d_ds41_elem.*`, `r4d_ds41_walk.*`, `r4d_ds41_sparse.*` | elementwise glue, row walk helpers, sparse helpers (some shapes are `.hip`/`.inc` shared with the AMD tree — edit the `.metal` twin) |
| `libr4d/r4d_ds41_ggml_shapes.inc`, `r4d_ds41_sparse_shapes.inc`, `r4d_ds41_elem_shapes.inc` | worked shape tables used by both backends' rows; touch only with a matching `.metal` row |
| `arch/deepseek41/` | the model plugin: op list, **gates** (when a lever is allowed: `live≥32k`, `T≥16·ne`, `M≥64`, …), config keys |
| `abi/` + `docs/OPS.md` | op schema contract between arch and kernels — the source of truth for operand order/dtypes |
| `libref/` | host oracle: **every op without a `libr4d` band runs here** (slow); `--debug-accept-reference-kernels` is a dev flag that lets that happen |
| `spechub/` | speculative verify rows (DSpark / MTP), `sample_topk` |
| `core/`, `core/device/` | engine: scheduler, KV, buffers, Metal device backend |
| `tools/bench*.mm` | committed **row benches** (compile one `.metal` file + timing, no radiance build) |
| `tools/rad_kbench.cpp`, `data/kbench_rows/rec*.rkb` | `rad-kbench` fixtures, one per slice family (`rec145_index_gather`, `rec148_dense_f32`, …) + `*.txt` coverage/manifest rows |
| `docs/reports/NNN-*.md`, `tasks/NNN-*.md`, `docs/plans/rc2-roadmap.md` | the slice's evidence, its contract, the roadmap |
| `deploy/mac/mac-daily.yaml`, `scripts/mac/` | daily config (paths are the reference Mac's), `mac-build.sh` / `mac-smoke.sh` / `serve-mac-daily.sh` |

---

## 2. Build, serve, verify

```bash
# build (Apple clang + make; Metal on, HIP off, FFmpeg AUTO → vision when ~/ff exists)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=AUTO -DRAD_WITH_METAL=ON
cmake --build build -j8
ctest --test-dir build --output-on-failure        # 200+ host tests, no GPU
# remote Mac gate (rsync + build + binary answers)
bash scripts/mac/mac-build.sh && bash scripts/mac/mac-smoke.sh
```

Serve a test instance (port substituted into a temp yaml; **daily `:8000` down first**):

```bash
RADIANCE_BIN=$PWD/build/bin/radiance scripts/mac/serve-mac-daily.sh 8020
```

The committed yaml carries the reference Mac's absolute `server.radiance-home:`; on your machine
set it to your `build/radiance_home` (`lsof -p <pid> | grep libr4d` shows what is really loaded).
`debug-selection: true` in the model block prints which row each op resolved to;
`--debug-accept-reference-kernels` is what a dev serve needs while `libref` stands in for an op —
production must not need it.

Correctness gate (no model weights, no card needed for the fixture replay):

```bash
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/rad-kbench --fixture data/kbench_rows/rec148_dense_f32.rkb --all-rows   # a slice's fixture
build/bin/rad-kbench --fixture data/kernels.rkb                                  # the big default set
build/bin/rad-kbench --fixture data/kbench_rows/rec145_index_gather.rkb --all-rows --coverage data/kbench_rows
```

New rows owe a fixture: `--record-rows FILE` (replay mode, moves cases into every row's constraints)
or `-m model.rad --record FILE`; replay with `--all-rows`, write the coverage files with
`--coverage-write`. Quote the worst `rel_l2` in the report.

---

## 3. The slice loop (do it in this order)

1. **Cut the branch** `night/<NNN>-<slug>` off `main`; open `tasks/NNN-<slug>.md` from the
   previous task file (What / How / Acceptance bar / Result). Write the goals as *family + %*.
2. **Profile first, on a quiet `:8020`, before any edit.** Temp copy of `deploy/mac/mac-daily.yaml`
   with `profile-ops: true` under the model, then
   `RADIANCE_PROFILE_EVERY=1 RADIANCE_BIN=… scripts/mac/serve-mac-daily.sh 8020`.
   One long (130k) prompt with `max_tokens 4` (spec ON), diff two consecutive
   `per-op timing, rank 0` tables → **family ms, calls, share of step/prompt**. No lever without
   this table. `profile-ops` is a yaml key, not a CLI flag (`radiance` takes only `--config`).
3. **Pick the family with the share** and read its rows: the `.metal` kernel, the `.mm` dispatch
   (band constraints), and `arch/deepseek41` for the gate that selects it. If the top families are
   already fused glue (138/141/149), take the next family down — do not re-fuse glue.
4. **Row bench before serve A/B.** Copy the closest `tools/benchNNN.mm`: it compiles one `.metal`
   directly (`clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation tools/benchNNN.mm -o /tmp/benchNNN`,
   then `/tmp/benchNNN libr4d/<file>.metal`), prints `rel_l2 maxabs nonfinite bitdiff` and
   `NEW_TIME/OLD_TIME ms` at the real (M, N, K) shapes. A win must show here first; if the row
   bench is < 5 %, stop and report a miss rather than spending a serve window.
5. **Serve A/B, paired.** Same binary; arm A = default, arm B = your `RADIANCE_*` rollback (=0 or 1);
   same prompt, fresh prefix cache, one request per arm per window, profiled family ms **and**
   unprofiled wall (`prompt_ms` at 130k, step ms / `predicted_ms` at 22k). Check the 22k/short arm
   for > 2 % regression. Then reconnect the daily and smoke it.
6. **Correctness:** `ctest` host suite + every kbench fixture that reaches your op (`--all-rows`,
   `--coverage`), plus the slice's new fixture if you added rows. State what is exact (md5 / bitdiff)
   and what is tolerance-bound.
7. **Report `docs/reports/NNN-<slug>.md`**: the profile table → the lever → row bench → serve A/B →
   kbench → rollback flag → what failed. Fill `Result` in the task file, one line in `MEMORY.md`.
   Update the outcome table of `docs/plans/rc2-roadmap.md` when the slice closes.
8. **Commit + push:** code commit (kernel + wiring), docs commit (report/task/roadmap), then
   `git push fork night/NNN-<slug>`. No merge.

---

## 4. Kernel-tuning map — DeepSeek‑V4.1‑Flash (what to touch for which profile family)

Prefill shapes are **chunked** (e.g. M = 6144-token chunk, tails of 16/17 tokens), decode shapes are
**M = 1 + drafts** (1..6 with adaptive draft depth), concurrency adds `T` rows (7..63 band at N>1).
Bands are chosen by `M` and gate conditions in the `.mm`; read the gate before tuning a row.

| profile family | file(s) | notes / current levers |
|---|---|---|
| `index_score` (dense long-ctx prefill, `live ≥ 32k`) | `r4d_ds41_attn_metal.mm` (`ds_index_score*`), `r4d_ds41_attn.metal` | 145: block-8 gather + kf8 H32 (`RADIANCE_INDEX_KEEP=0` full scan); `RADIANCE_INDEX_SCORE_Q4=0` older kernel; `RADIANCE_INDEX_SCORE_SPLIT`, `RADIANCE_INDEX_TOPK_SPLIT` |
| `attn_sparse_sink` (long prefill) | `r4d_ds41_attn.metal` (`lf8_ws` wide band, `lf8_wb` rollback), `.mm` | 147: single-pass bf16 PV (`RADIANCE_ATTN_WS=0` → old two-pass; `RADIANCE_ATTN_KW=0` off the wide path) |
| decode attention SGMM (M≤6) | `r4d_ds41_attn.metal`, `.mm` | 151: float2 split-part I/O (`RADIANCE_ATTN_DEC_VEC=0` scalar stores). Glue is folded — the next win is key-row sharing / a 16-head tile |
| `mhc_mix` (decode step family) | `r4d_ds41_attn.metal` / `_dense` / fuse rows | 143: 106 ops / 106 launches; `RADIANCE_HC_G`, `RADIANCE_DEC_FUSE`, `RADIANCE_DEC_FUSE2` |
| prefill MoE (`moe_gemm_ggml` q128w) | `r4d_ds41_moe.metal`, `r4d_ds41_moe_metal.mm` | 146: warp-active 64-col q128 tile `gg_nax_moe_dev_*_q128w` (`RADIANCE_MOE_Q128W=0` → 137's q128; `RADIANCE_MOE_Q128=0`, `RADIANCE_MOE_QXQ=0`, `RADIANCE_MOE_HOT=0`, `RADIANCE_MOE_M2=0` reach older rows) |
| decode MoE (slot list, M≥4) | same | 149: slot-list compaction + indirect grid (`RADIANCE_MOE_SLOTS=0` → 116's grid). N=4 is still ~4.6× linear — biggest decode lever |
| `gemm_nt_f32` (router f32-W N=384 K=5120, compressor bf16-W N=1024 K=5120 at M≥64) | `r4d_ds41_dense.metal` (`ds_nax_gemm_nt_f32`), `_dense_metal.mm` | 148: Metal 4 `matmul2d` 64×128×32, half-staged x/W → f32 (`RADIANCE_DENSE_F32_NAX=0` → c4 bucket). rel_l2 ~2e-4 from half-staging; greedy md5 identical |
| `gemm_nt_ggml` prefill (q128 int8 / ggml dense) | `r4d_ds41_dense.metal`, `_ggml_metal.mm`, `_ggml_i8.metal` | 131–137 landed q128; 153: `M 7..63` band row-chunks onto the M≤6 shared-weight kernels (`RADIANCE_GG_BATCH=0`); `RADIANCE_DENSE_K128`, `RADIANCE_GG_MMA_Q8`; 150: narrow-B M=4 tensor GEMM is **opt-in** `RADIANCE_GG_NARROW=1` (slower on this Mac, default off) |
| `dspark` verify rows (`dspark.fc` gemm_nt bf16 + host `sample_topk`) | `spechub/`, `r4d_ds41_ggml_*` | 144: two rows per coupled-verify step; `RADIANCE_DS41_DSPARK_CAND`, `RADIANCE_DS41_COUPLE_QTEMP` |
| KV / rope / elem glue (`act_mul`, `add`, `embed`) | `r4d_ds41_elem.*`, attn `.metal` | 138/141 fuse families; `RADIANCE_KV_I4R_ROTATE`, `RADIANCE_ATTN_KC`/`_KW` are attention window knobs — check the gate |
| vision tower (`embed_attn`, `gemm_nt_bias`, `act_mul`, `add`) | mostly **`libref` today** | image TTFT ~374 s because the rows are host refs; Metal rows for the tower are the top named lever (154 report) |

Every `RADIANCE_*` knob and its default is one grep away:
`grep -n "getenv" libr4d/r4d_ds41_*_metal.mm arch/deepseek41/*.cpp`. New knobs follow the same
pattern (read once, default on, honest name).

---

## 5. Measurement hygiene (the difference between a −26 % and a −20 % artifact)

- **Same window, paired arms.** One serve process, arm A then arm B (env change = restart, the
  model reload is ~10 s), same prompt file, `cache 0` both times. Profiled and unprofiled runs
  never mix. Re-run the baseline if the lever's arm ran after a long idle.
- **"already held" memory reads at boot** (startup log: `already held … GiB`) are noisy after a
  night of builds; a fresh boot can be slower than a warm one for the first request. Ignore the
  first request after a boot; discard a pair if the two arms' boot lines differ by > 2×.
- **Profile tables inflate the step** (~1–3 ms); the unprofiled pair is the number that ships.
- **Quick bars are noisy** (BetterBench quick = 5 passes). Quote the combined metric and the depth
  curve, not a single category.
- **Kbench floors stay green**: `rows_ggml`, `rec78`, `rec91c_attn`, `m3`, `rec74 --op index`,
  `rec93b`, `rec97`, `rec113/116/121`, `rec140`, `rec141` — plus your slice's own fixture.
  A red floor is a regression until proven a stale fixture (`--strict` tells you).
- **Determinism**: three greedy repeats in one process → same md5, recorded in the report.
- **The daily is sacrosanct**: `:8000` is what the user chats with. Down for the window only,
  restored and smoke-tested before you close the report.

---

## 6. Report / commit conventions

- `docs/reports/NNN-slug.md`: header line — branch, rebase base, **Rollback env**, code commit —
  then sections: profile → lever → row bench → serve A/B (both arms, ms) → correctness → honest
  misses. Markdown tables, real numbers, no screenshots.
- `tasks/NNN-slug.md`: `Status: done`, `Size: S/M/L`, `Base: main @ <sha>`, `Branch`, and a
  `Result` bullet list that mirrors the report.
- Commit messages: `145: index_score candidate-block gather (block 8, kf8, H32, live>=32k)` — slice
  number first, one line. Docs commit after the code commit. Push to `fork night/NNN-slug`.
- `MEMORY.md` (repo root) gets one line for the slice (what + number); the roadmap outcome table
  gets the row. Never rewrite someone else's report line.

## 7. Named next levers (keep this list honest)

1. **Vision tower Metal rows** → image TTFT 374 s → seconds.
2. **Decode breadth**: extend the M≤6 shared-weight/wave rows to `T > 6`; MoE at N=4 (49.5 ms);
   decode-attn key-row sharing / 16-head tile.
3. **Prefill toward AMD (~3.3k)**: tensor-core rows for quantized dense `gemm_nt_ggml` (148 did
   f32 only); the 146 MoE tile's narrow band; indexer/attn follow-ups (145/147 showed the shape).
4. **Release hygiene**: multi-pass BetterBench (`--passes 20`) for publishable numbers; shrink the
   libref band count (startup `kernel selection … libref (host) N` → ops that still resolve to ref).
5. **Decide** 150 (keep opt-in / drop) and 152 (int8 KV) — both still open.
