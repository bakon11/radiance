# 125 — scheduler policy on the fixed indexer + `index_score` grid.y + `ngram_ids` M=6 crash

**Status:** done
**Size:** M · **Base:** `mac/metal` @ `17e96dee` · **Branch:** `night/125-scheduler-polish`
**Deadline: report + push by 01:30 CST.**

## Result

`ref_ngram_ids` refused `num_accepted` values its window admits (0 after a fresh
`StepSlot::n_acc` → the M=2 `invalid argument` at log:46214; `M+1` when a verify kept every row
→ the M=6 `shape` crash at log:44264 that killed the daily): it now reads `num_accepted` 0 at
offset 0 and clamps the offset to `W - ctx`, keeping the window-write refusal; test row
`op_ngram_ids_ds41_verify_window` (heads 24 / ngram 4 / eos 2, `[4,1,8]`, M=6 at nacc 6, 0, 7 +
general M=7) passes (775 checks). `index_score` splits each row's reach over `grid.y` for
prefill runs (`parts = clamp(2048/M, 1, 8)`): row bench M=256 5.57→4.73 ms @22k, 25.5→20.8 ms
@112k (−15/−18 %), kbench `rec74 --op index` 10/10 exact 0.000. `--prefill-interleave auto`
floors to 1 while a decoder waits (`sched_test` updated). `:8020` fixed build, chunk 3072: 22k
single TTFT 17.74 s / 36.1 tok/s / step 59.8 ms; 112k single 95.80 s / 43.8 tok/s / 68.0 ms;
22k beside 112k 9.4 tok/s, 45 held steps; 4×22k 4.5/23.3/21.3/41.4 tok/s, held 26/48/64/64.
Chunk 6144 gives no single-row win (TTFT within 1 %) and its concurrent pair hit an expert-slab arena device error, so 3072 stays; `auto` beats fixed `--prefill-interleave 1` (22k-beside-112k 9.4 vs 1.2 tok/s; 4×22k 4.5/23.3/21.3/41.4 vs 1.4/5.6/9.9/13.8). Gate `e8c1446edfcf0093`
PASS (code `02026992`), report gate below; no merge.

## What

124 fixed the indexer (long-ctx step 70–81 ms; 22k 32 tok/s, 112k 45 tok/s single-client) and left these items on the table:

1. **Live crash**: libref `ngram_ids` refuses `M=6` on `geometry {heads=24 ngram=4 eos=2 M=6144}` — the daily died at step 141 when a tools request decoded past its draft rows (log line ~44264). Fix the host op so it accepts M=6 / general M, with a test row.
2. **`index_score` grid.y = 1** (117's open item): 8 calls, 0.9 ms @22k but ~10 ms @112k prefill rows; the fixed 112k step (80.9 ms) is still 10.5 ms above 22k (70.4). Split rows across `grid.y`, row bench at 22k/112k widths, exactness check vs base.
3. **Scheduler policy**: `--prefill-interleave auto` floors to 0 when a decode step costs more than a quarter of a chunk step → live `engine_steps_held_total 0`, decoder got 1 token per mixed step (0.033 tok/s). Add a `max(1, n)` floor when a decoder is waiting (or an `auto:1` option), A/B on the fixed build.
4. **`--busy-prefill-chunk 3072`** (half of the 6144 chunk): two prefills share one mixed step. Try 6144 and report.

## How

1. Read `docs/reports/124-longctx-realprofile.md` (Recommendation / follow-ups + live counters) and `docs/reports/117-attn-longctx.md` (`index_score` grid.y item). Read the crash lines in `~/ai/logs/radiance-mac.log` on the Mac (~44264) and the libref `ngram_ids` op + its geometry.
2. Fix the `ngram_ids` M=6 refusal first (real crash): host op + test.
3. `index_score` grid.y split: `libr4d/r4d_ds41_attn.metal` kernel + launcher grid; row bench prefill widths 22k/112k + kbench exact vs base.
4. Scheduler: code change for the `max(1, n)` floor + knob; measure on `:8020` (fixed build): single 22k & 112k (TTFT, tok/s, tok/step, step ms); 4 concurrent 22k requests (per-stream tok/s, steps_held); band `--prefill-interleave auto` vs floor; `--busy-prefill-chunk` 3072 vs 6144.
5. Pick the winner, make the default sane (flags documented), report + Result + MEMORY; gate PASS; push branch `night/125-scheduler-polish`; no merge.

## Acceptance

- `ngram_ids` M=6 accepted (test row proves it; smoke).
- `index_score` grid.y: row bench before/after (22k/112k prefill) + kbench exact (bit-equal or declared delta).
- Scheduler table: auto vs floor at 22k, 112k (single) and 4×22k concurrent — per-stream tok/s, tokens/step, `steps_held`; busy-prefill-chunk A/B.
- Gate PASS; report `docs/reports/125-scheduler-polish.md`; Result in task; MEMORY line.

## Constraints

- **Mac is free now** (no flag to wait on). ssh `-i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`; `:8020` only, kill after; **`:8000` daily is LIVE — leave it alone, never kill/restart it** (its pid may change under you during the merge wave — that's us, not a failure); TF parked; AMD `:8010` untouched; `deploy/mac/mac-daily.yaml`: keep `api-key-env` commented.
- Repo root `/home/don/llms/models/research/radiance-mac` (worktree `.worktrees/night/125-scheduler-polish`).
- Commit as you go. Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/125-scheduler-polish`; Harbor denies `-f` — delete the remote branch then push -u.
- Gate: `cd <worktree> && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD" --json` (no `--repo` → it defaults to the main checkout).
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Mac build dir is shared: if `dlopen` complains about an unknown `_r4d_*` symbol after a rebuild, `make -C build clean` then rebuild (stale objects from another tree — seen twice).
