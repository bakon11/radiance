# 145 — long-context prefill: indexer wide tiles + candidate-block gather

**Status:** open · **Size:** M–L · **Base:** `mac/metal` @ `21e556af` (docs-only since 144 merge; code tip gate `6453bbce48b76541`) · **Branch:** `night/145-prefill-indexer`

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
