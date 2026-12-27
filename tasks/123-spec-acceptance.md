# 123 — spec acceptance: adaptive depth on Metal (the tok/step cap)

**Status:** ready
**Size:** S–M · **Base:** `mac/metal` @ `cafdb79e` · **Branch:** `night/123-spec-acceptance`
**Deadline: report + push by 20:00 CST.**

## What

`docs/plans/decode-halving.md` §5 #6 (was parked): "3.3 tok/step is the cap that turns 40 ms/step into 82 tok/s." 114 landed the Metal `dflash_couple_propose` row → `draft-depth: adaptive` now starts (1..5).
Job: measure the real DSpark acceptance on the Mac battery (tokens per verify step for doc / code / chat) with the current daily config (fixed depth 5), then test the levers we have:
- `draft-depth: adaptive` (1..5) vs fixed 2/3/4/5;
- any available policy knobs (log showed `draft-max-lanes`, `draft-min-accept` 0.00 … — read the config/options: `deploy/mac/mac-daily.yaml`, the draft policy options in `core/`/`arch/`, 108 + 114 reports);
- TF's adaptive-depth scheme from the 107 research (`docs/research/decode-research-107.md`) if it names one.
Goal: a config (not a kernel) that raises tok/s on the battery — or an honest "no gain" with numbers.

## How

1. Read the plan §5 #6, `docs/reports/114-dflash-row.md`, `docs/reports/108-*.md`, `docs/research/decode-research-107.md`, `deploy/mac/mac-daily.yaml`.
2. Measure the battery on `:8020` (doc, code, chat/hello/haiku rows) with the current config → tok/s, ms/step, tokens per step (steps and completion lengths from the usage/timings).
3. A/B the adaptive/depth variants (same prompts, same window); pick the best; if it wins, put the config in `deploy/mac/mac-daily.yaml` (keep `api-key-env` commented).
4. Report `docs/reports/123-spec-acceptance.md` + Result + MEMORY; gate PASS; push fork `night/123-spec-acceptance`; **no merge**.

## Acceptance

- Battery table: report tok/s + tok/step per candidate on doc/code/chat; no silent content re-pin (if content changes, say so);
- config diff if a winner; gate PASS on final tip; report + Result.

## Constraints

- **Mac is serialised: wait for `/home/don/.hermes/cache/scratch/mac_free_122` (poll 60 s) before any ssh/build/bench**; 120 → 121 → 122 own the Mac until their reports; do host-side reading/maths first. When done: `touch /home/don/.hermes/cache/scratch/mac_free_123`.
- ssh `-i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`; `:8020` only, kill after; **`:8000` daily is LIVE** (Radiance Metal, `cafdb79e`, pid 83545) — leave it alone; TF parked; AMD `:8010` untouched.
- Repo root `/home/don/llms/models/research/radiance-mac` (worktree `.worktrees/night/123-spec-acceptance`).
- Commit as you go. Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/123-spec-acceptance`; Harbor denies `-f` — delete remote branch then push `-u` if non-ff.
- Gate: `cd <worktree> && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json` (ccache `__FILE__` quirk: rebuild text/quant/recipe test objs with `CCACHE_DISABLE=1`).
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.

## Result

**Result:** config change in `deploy/mac/mac-daily.yaml` — `kernels: libr4d,libref,spechub`,
`draft-depth: adaptive`, `draft-depth-lawless: 3` (`api-key-env` stays commented);
`num-speculative-tokens` stays 5 (DSpark's `block_size` is 5, so `num-spec 2/3/4` is refused at
startup). Fixed depth 5 battery acceptance on `cafdb79e`: **doc 3.05 tok/step** (42 decode steps,
128 tokens, 210 drafts / 88 accepted = 41.9 %), **code 3.56** (36 / 128 / 180 / 95 = 52.8 %),
**chat mean 2.78** (29x37 3.00, haiku 1.44, 17x23 4.00, hello 2.67); tok/s doc 44.67, code 53.23,
chat mean 44.11. `adaptive 1..5` alone is a no-op on the greedy battery (210/88, 180/95, tok/s
within noise). `adaptive + draft-depth-lawless: 3` cuts greedy verified drafts to 3 and **wins
every row**: doc **49.69** tok/s (+11.2 %, 2.91 tok/step, 58.55 ms/step vs 68.23), code **58.90**
(+10.7 %, 3.20 tok/step, 54.33 vs 66.80), chat mean **53.44** (+21.1 %); all six contents
byte-identical (`390e9825 b9744b10 78fde286 a771e398 c2f6cbc4 45578d2c`) — no re-pin.
`draft-depth-max: 3` gives the same greedy numbers (49.67 / 58.82) but caps sampled rows;
`lawless: 2` is best on haiku/hello/29x37 but loses code (52.40) and 17x23; `lawless: 4` is
48.49 / 54.89; `draft-min-accept: 1.8` gives haiku 30.20 but collapses doc to 23.17 (119 steps)
and re-pins doc (`6aa2c7bc`, 447 chars), same misfire as 108. Report
`docs/reports/123-spec-acceptance.md`; artifacts `~/m123` (Mac) + `~/.hermes/cache/scratch/m123`
(host). Gate: see the final gate line below; no merge.

**Gate:** `gate radiance-mac --repo <worktree> --json` on the rebased tip `314e9856` (base
`mac/metal` @ `9a034c2f`, 120 merged): **`bb8d021b3368c840` PASS** — 94.3 s, 3 steps:
build-host 40.6 s (202 fast tests, 100 %, `declare_matrix_test` / `dflash_couple_row_test` skipped),
build-mac 53.5 s, smoke-mac 103 ms. Branch `night/123-spec-acceptance` rebased onto `mac/metal`
(the only conflict was the `MEMORY.md` tail: 120's line and this slice's line both kept); no merge.
