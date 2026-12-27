# 145 — long-context prefill: indexer wide tiles + candidate-block gather

**Status:** done — 130k `index_score` family −26.57 % (target ≥25 % met; stretch ≥40 % missed), 22k flat, 175k TTFT not run · **Size:** M–L · **Base:** `mac/metal` @ `21e556af` (docs-only since 144 merge; code tip gate `6453bbce48b76541`) · **Branch:** `night/145-prefill-indexer`

## What

At 130k the 21-chunk prefill is ~69 s; `index_score` is the growth term: 15 512 ms after 142
(22 % of device sum), per-chunk 191 → 1 780 ms linear in the live compressed reach (142 report).
`index_topk` 1 125 ms, `index_candidates` 259 ms. Whole-prompt rate is 1.885k tok/s (BetterBench:
flat 1.97–2.00k @ 6k–47k; 22k quiet ~2.1k).

Research (rc2-roadmap §Research): `mlx-serve` #1574 on M5 NAX — `idx_nax_wide` 32×32×128 NAX (4
simdgroups, unrolled K=128) and **`idx_nax_wide_gather`** (zero-TG 16×32×32 NAX, **skips unpicked
blocks**): 1.64–13.34× on the L1+ candidate-block indexer layers (21.4 → 1.603 ms at 8192×32768,
nc=2048). Whole 128k prefill −1.33 %. Source: github.com/ddalcu/mlx-serve/pull/1574.

**Goal: cut the `index_score` family at 130k ≥25 % (stretch ≥40 %), without regressing the 22k
row by >2 %, by doing what #1574 does where it maps onto our indexer graph — (a) skip blocks the
candidate stage already excluded on the candidate-block layers, (b) wider NAX tile shape /
unrolled K in the score kernel.** Profile first, then ONE lever (or two if both are small), gate.

## How

1. Quote the base gate `6453bbce48b76541` — no pre-edit re-gate (base is 144's gated merge + docs).
2. Quiet `:8020` profile at the 130k prompt at tip (`profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`,
   `max_tokens 4`, spec ON, 129/136/142 method) — get the per-chunk `index_score` table and the
   per-op call/row_part shape. Confirm the growth is still index_score at this tip (142's number
   is the bar; re-measure, do not trust a stale row).
3. Read `libr4d/r4d_ds41_attn.metal` (`ds_index_score_q4`, `ds_index_topk`, `ds_index_candidates`)
   + `arch/deepseek41` indexer launcher and `docs/reports/142` — map our graph (6 indexer layers:
   3 ratio-1 + 3 ratio-2, 24 row_part runs of 256 rows at 6144 chunk) onto the #1574 design
   (full-scan L0 vs candidate-block L1+). If our candidate list is already applied before scoring
   on some layers, say so with file:line — then the levers are tile/K shape and parts/row_part.
4. Land ONE lever (rollback env knob, default on), e.g.:
   - score only the selected candidate blocks on the candidate-block layers (gather-skip), or
   - a wider NAX tile / unrolled K in `ds_index_score_q4` (keep bit-exactness of per-d order if
     possible; if association drift, record md5 of the 22k spec-OFF and the 130k content for both
     arms and say so).
5. Row bench (committed `.metal` file, not scratch) + kbench rows that RUN any new kernel and
   compare values (worst rel_l2 quoted), floors (`rows_ggml`, `rec78`, `rec91c_attn` 144/144,
   `m3` 56/56, `rec74` + `--op index` 10/10, `rec93b`, `rec97`, `rec113`, `rec116`, `rec121`,
   `rec140`, `rec141`). Quiet `:8020` A/B at 130k (and a 22k regression check) — paired same
   window, base build vs slice build; report `docs/reports/145-prefill-indexer.md`, Result in this
   file, one MEMORY.md line, gate PASS digest on the pushed tip, push `fork night/145-prefill-indexer`,
   **no merge**.

## Acceptance

- 130k `index_score` family −25 % vs the same-window base build (stretch −40 %), whole
  `prompt_ms` not worse at 22k (>2 % regression = fail) and improved at 130k.
- Exactness: kbench floors pass; content determinism recorded (md5 both arms at 22k; 130k too).
- Gate PASS on the pushed tip; report with the family table before/after + the committed bench
  command + the exactness numbers. No new dead symbols; new kernel has a kbench fixture.
- Report says which band each lever applies to and any layer it does not reach.

## Stretch (not acceptance)

- 130k `prompt_ms` ≤ 64 s (was 68 994 ms); 175k TTFT ≤ 90 s.

## Harness (paste-ready, this Mac line)

- **Mac `:8000` daily is UP (RC1) — and the standing rule (fact 2035): while any `:8020` test
  instance runs, `:8000` is DOWN.** Stop the daily listener first (`lsof -tiTCP:8000 -sTCP:LISTEN`,
  terminate, confirm 0 listeners), keep it down the whole test/build window, restart once at the
  end (`RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash
  scripts/mac/serve-mac-daily.sh 8000` from the daily copy; wait ~50 s + /v1/models 200 + a
  `Reply with exactly: back online.` smoke). Never leave both up.
- Serve `:8020`: copy `deploy/mac/mac-daily.yaml` to a temp yaml, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\1port: 8020/' <tmp>`, launch
  `~/ai/src/radiance-mac/build/bin/radiance --config <tmp>` in the background, poll
  `http://127.0.0.1:8020/v1/models` for 200 (up to 360 s), kill by PID. Profile: add
  `profile-ops: true` to the temp yaml + env `RADIANCE_PROFILE_EVERY=1`.
- Shared tree `~/ai/src/radiance-mac`; rsync/build via `MAC_SRC=ai/src/radiance-mac bash
  scripts/mac/mac-build.sh` or the gate step; check the daily copy's yaml `radiance-home` after
  any rsync of `radiance-mac-daily`.
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture <rkb> --all-rows [--report]`;
  fixtures in `data/kbench_rows/*.rkb` (`rec74` with `--op index`).
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>`
  (fast with warm ccache; the `text_test`/`quant_test`/`recipe_test` `__FILE__` trap in build-host
  → rebuild those three `.o` with `CCACHE_DISABLE=1` and re-gate).
- Mac lease: free now (`mac_free_144` exists); when completely done (your server killed, daily
  restored) `touch /home/don/.hermes/cache/scratch/mac_free_145`.
- Commit early and often, push `fork night/145-prefill-indexer`, Result into this task file + one
  `MEMORY.md` bullet at the end, gate, **no merge**.

## Result (145)

- **Lever landed:** candidate-block gather in `index_score` on the candidate-consuming ratio-1
  indexer layers (l = 24/28/32/36, CED band rows; layer 20 producer and ratio-2 layers 2/8/14
  stay full scan). `index_score` gains optional `block` param + optional `keep` input; Metal
  `ds_index_score_q4` lists kept blocks per grid.y part (≤2048), fills unkept columns `-inf`, dots
  only kept blocks with the same per-d fma order (bit-exact kept positions). Rollback/A-B env
  `RADIANCE_INDEX_KEEP=0`; arch declares keep only when `uses && cand_block==8 && cand_blocks<=2048`.
  Files: `abi/rad_op_schemas.h`, `arch/deepseek41/deepseek41.cpp`, `libr4d/r4d_ds41_attn.metal`,
  `libr4d/r4d_ds41_attn_metal.mm`, `libr4d/r4d_ds41_sparse_shapes.inc`, `libr3d/r3d_shapes.cpp`,
  `libref/ref_shapes.cpp`, `libref/ref_sparse_kv.cpp`, `tools/rad_kbench.cpp` (`--kv-cache-dtype
  fp8`), `tools/bench145.mm`, `data/kbench_rows/rec145_index_gather.{rkb,md}` + coverage txt.
- **Result:** 130k quiet `:8020` profile arm `KEEP=0` → default: `index_score` 15 480.4 → 10 999.1 ms
  (−28.95 %), family 16 867.5 → 12 385.1 ms **−26.57 %** (target ≥25 % met; stretch ≥40 % missed),
  profiled `prompt_ms` 71 429.8 → 65 342.0 ms (−8.52 %); unprofiled 130k `prompt_ms` 69 676.4 →
  65 198.9 ms **−6.43 %**. 22k flat (live < 32 768 gate off; same kernel path; profiled family
  541.3 → 543.7 ms +0.4 %; warm pairs ≤0.2–0.95 %, no >2 % regression). 175k not measured.
- **Exactness:** row bench (`tools/bench145.mm`, committed `.metal` sha256 `5468ad2f…63f4`):
  130k parts 32 full 14.117 → gather 2.150 ms (6.57×; parts 8 6.93×), kept bitdiff 0 on 4 194 304
  kept positions, all unkept exactly `-inf`; 22k parts 32 2.619 → 2.046 ms (1.28×). kbench
  `rec145_index_gather.rkb` 80/80 exact 0.000e+00; rollback arm fails the 8 block-8 device cases
  (72 passed, 8 failed) — fixture reaches the gather branch. Floors: rows_ggml 22/22, rec78 40/40,
  rec91c_attn_m3 56/56, rec91c_attn 144/144, rec74 29/30 (pre-existing mhc_mix hc=8) + index
  10/10 exact, rec93b 16/16, rec97 4/4, rec113 8/8, rec116 8/8, rec121 8/8, rec140 12/12, rec141
  14/14. Content md5: spec-OFF deterministic 22k `7e6de7fe85a11d871afa0b21c2deb7a4`, 130k
  `f6d2c105fe70cd8f5a2aeedc6660efc9` in both arms; spec-ON paired 22k `b4892c858d370a8376d9c5674ed8e573`,
  130k `cc6c3a485fa86b62502238edffc13963` both arms (spec-ON content varies per boot as 132/135/138).
- **Gate:** code commit `cfc7ba54` gate **`ffb981d8977c4888` PASS** (build-host 202/202,
  build-mac, smoke-mac). Report `docs/reports/145-prefill-indexer.md`; fork
  `night/145-prefill-indexer`; no merge. Mac `:8000` listener stopped before any `:8020` serve and
  kept down through the window; daily restored once and smoked; `:8020` dead; lease touched.
