# 133 — `ref_ngram_ids` refuses a live verify step at M=3 (engine stops on a 226k request)

**Status:** done · **Size:** M · **Base:** `mac/metal` @ `053ed733` (130 merged) · **Branch:** `night/133-ngram-refuse`

## Result

The fired check is `ref_ngram_ids`'s negative-`num_accepted` refusal (`libref/ref_ngram.cpp`,
`RAD_E_INVAL`): the logged `{heads=24 ngram=4 eos=2 M=6144}` decode verify step (`i32[3]` tokens,
state `[4,1,8]` → `W=8`, `cu [2]` → 1 sequence of 3, `i64[4]` mult, `i64[24]` vocab/offsets,
`i32[1]` cache_idx/has_init/num_accepted, `ids [3,24]`, ahead absent) passes every shape and window
check (`ctx=3`, `per=8`, 72 = M·heads, write `ctx-1+3 = 5 <= 8`); only `num_accepted` (which the
engine passes from `batch->num_accepted` — `StepSlot::n_acc` via `ADV_TRUNK` on a card row, else the
staged `e.n_accepted`) was negative. Fix: dropped the negative refusal; `read_off` already treats
any `num_accepted <= 0` as offset 0 and clamps `o` to `W - ctx`, so a geometry-selected live step is
never refused on data. Repro `op_ngram_ids_ds41_verify_m3` replays the exact shapes with
`num_accepted` -1/0/1 (old code: `invalid argument`; fixed: 378 checks over 1 case green). `ref_test`
186152 checks / 450 cases, 0 failed; fast suite 202/202. Code gate `364ccd7f4812815a` PASS on
`e2438399` (citation commits are docs-only). Report `docs/reports/133-ngram-refuse.md`; fork
`night/133-ngram-refuse`; no merge.

## What

The Mac `:8000` daily **stopped serving** on 2026-12-25 ~18:30 UTC on a 226k-token tools request
(`~/ai/logs/radiance-mac.log` lines ~50216-50237, 130 build = 053ed733 line):

```
E kernel ref_ngram_ids (libref, no tunables, host domain) refused op 'ngram_ids' at M=3
  [band M<=6144] geometry {heads=24 ngram=4 eos=2 M=6144}
  operands {i32[3] i32[4,1,8] i32[2] i64[4] i64[24] i64[24] i32[1] i32[1] i32[1] i32[3,24] ...}
E step 171 failed: invalid argument -- the engine cannot continue
E model DeepSeek-V4.1-Flash: stopping: the step loop failed with invalid argument
```

i.e. `libref/ref_ngram.cpp` `ref_ngram_ids` returned `RAD_E_INVAL` (or a shape error logged as
invalid argument) on a q=3 verify step. 125 added clamps for `num_accepted` 0 and a too-deep
verify (`ctx - 1 + (eot - bos) > W` → shape error), so this is another edge of the same contract.

**Goal: find the exact check that fired for this operand set, fix the root cause in
`libref/ref_ngram.cpp` (the engine must never refuse a geometry-selected live step), add a host
test replaying these exact shapes (M=3, state [4,1,8], cu [2] = 1 seq of 3, vsz/off i64[24],
nacc i32[1], ids [3,24], heads 24 ngram 4 eos 2), pass the gate, push, no merge.**

## How

1. Enumerate every `return RAD_E_*` in `ref_ngram.cpp`, map the logged operand list onto the
   parameters and the geometry (heads 24 → per 8, ngram 4 → ctx 3; W = state last dim 8; M band
   6144; n_seq 1; tok rows 3), and show which one fires — and the live values that trip it
   (read the engine side in `arch/deepseek41/deepseek41.cpp` ~L1846 `op("ngram_ids", …)` for what
   it passes: `num_accepted`, `ahead_ids`, `cu`, slot state).
2. Reproduce it in a host test (existing `ref_test` / libref test harness) with those shapes.
3. Fix the root cause with the sibling check(s) 125 already clamped (a refusal stops the engine →
   read the deepest window that fits, clip the write) rather than a one-case special.
4. Report `docs/reports/133-ngram-refuse.md` + Result + MEMORY, gate PASS, push branch, no merge.

## Constraints

- Mac `:8000` daily (pid 5991, 130 build) LIVE — never kill it; `:8020` only; no broad pkill.
- **Mac lease:** 131 runs on the Mac now, 132 queues behind it; you queue behind 132 — poll for
  `/home/don/.hermes/cache/scratch/mac_free_132` (60 s) before any Mac ssh/build; do the whole
  host-side read/fix/repro first (the libref reference is host code — `ref_test` runs in
  `build-host`, no Mac needed for the repro). When fully done touch
  `/home/don/.hermes/cache/scratch/mac_free_133`.
- Worktree `.worktrees/night/133-ngram-refuse`. Gate command and traps:
  `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`
  (ccache `__FILE__` trap text_test/quant_test/recipe_test; stale `build/bin/radiance`).
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/133-ngram-refuse`.
