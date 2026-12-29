# 118-metal-2140-decode — merged-main M5U single-stream decode −43 %: root cause + fix

**Status:** FIXED · root cause = v2.14 merge hunk lost one comment-terminator line → drafter finish pass commented out
**Base:** `night/117-metal-2140-e2e` (`865c0399`) · **Branch:** `night/118-metal-2140-decode` · **Code commit:** `13e1c0a8`

**Result:** the −43 % single-stream decode was not a Metal / kernel / `kv_fs` / spechub regression: in
`b83ae04a` (the v2.14 merge) the line
`* immediately for a kind that is not its own. Skip publishing if draft CPU-tail lost rows. */`
was dropped from `core/engine.cpp`, leaving the comment opened at *"The drafter for the next step already ran
on the card…"* unterminated until the later `/* --draft-depth-load: … */` comment. That swallowed the whole
`if (!draft_rows_lost) { finish_block_drafter(so) / finish_serial_drafter(so) }` block in the step loop, so
`finish_block_drafter()` never ran → `Scheduler::block_end()` never ran → `draft_hi/lo` stayed 0/0 →
`draft_floor()` answered `ctx_len` on the hole → the reach guard (`next_lo − 129 + 1 ≥ lo`) declined drafting
on every decode step → the server ran at the unspeculated rate (~34 tok/s). Restoring the upstream line
(one line, both sides kept) puts C at A's numbers (see table); promote path follows quality.

## 1. Isolation (M5U `:8011`, 4-slot `mac-daily.yaml` shape; daily `:8000` stopped only for the window)

A = `~/ai/src/radiance-mac/build/bin/radiance` (RC8 `ad249f94`), C = `~/ai/src/radiance-214/build/bin/radiance`
(merged `865c0399` tip; core files sha256-identical to the worktree before the fix). Greedy 48-token probe
`/tmp/mac117_dec.py`, `~/ai/src/radiance-214` fixed build for the last two rows.

| arm | spec | code48 | prose48 | code48b | mean | decode steps | unspec rows | draft tokens | accepted | reach-declined | code48 md5 | prose48 md5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| A = RC8 | on | 66.67 | 47.92 | 65.25 | 59.95 | 57 | 0 | 171 | 87 | 0 | `6634a865…` | `abed76b4…` (len 260) |
| C = merged, pre-fix | on | 34.70 | 34.26 | 34.29 | 34.42 | 141 | 138 | 9 | 0 | 141 | `6634a865…` | `f74817c9…` (len 255) |
| A = RC8 | off | 35.39 | 34.41 | 34.97 | 34.59 | — | — | — | — | — | `9e1cff15…` | `1a879c2c…` (len 262) |
| C = merged | off | 35.74 | 35.13 | 35.07 | 35.31 | — | — | — | — | — | `9e1cff15…` | `1a879c2c…` (len 262) |
| A = RC8 (fresh re-run) | on | 66.71 | 47.97 | 65.27 | 59.98 | — | — | — | — | — | `6634a865…` | `abed76b4…` |
| **C = merged + fix** | on | **66.69** | **48.09** | **65.38** | **60.05** | 57 | 0 | 171 | 87 | 0 | `6634a865…` | `abed76b4…` |

- **Spec-off (a)** — A-off and C-off match (34.6 vs 35.3 tok/s; ~28.6 ms/step, ~141 steps / 144 tokens). The
  decode kernel path is the same speed in both arms, so suspect (ii)/(iii)/(iv) (Metal decode optimization,
  117's `kv_fs only when !ced`, spechub 2.13-vs-2.14 mismatch) do **not** cost decode throughput.
- **Spec-on (b)** — pre-fix C produces almost no drafts (9 / 0 accepted / 141 reach-declined = every decode
  step) while A drafts normally (171 / 87 accepted / 0 declined). C's pre-fix `34.42` rate equals the
  spec-off rate, i.e. C is running unspeculated. `RADIANCE_DEBUG_DRAFT=1` showed C gates
  `reach 250 … (window 129, floor 39, ctx_len 39)` then `floor 46, ctx_len 46`; A gates
  `ok 256 | reach 0 (window 129, floor 0, ctx_len 64)`. The floor = `ctx_len` means `draft_floor()` is
  answering the hole fallback because `draft_lo`/`draft_hi` are still 0/0: `block_end()` never ran.
- **4-conc** — pre-fix C's 4-conc aggregate still won (+10.1 %, TTFT p50 470 vs 624 ms in 117) because many
  concurrent rows hide the missing drafts; the defect is single-stream-specific proposal loss.
- **Kernel dirs (iv)** — `~/ai/src/radiance-214/build/radiance_home/kernels/` holds `spechub.so` 88104 B
  (built 09:42 from merged 2.14) vs `~/ai/src/radiance-mac/.../spechub.so` 87800 B (2.13); after the fix
  C's `draft_tokens_total`/`draft_accepted_total` exactly match A (171/87), so the 2.14 spechub plugin loads
  and accepts identically.

## 2. Root cause (diff `ad249f94` → `865c0399`)

`core/engine.cpp` — upstream v2.14 (`9de96b5f`, `v2.14.0`) lines 2578–2579:

```cpp
         * acceptance against the host's and publish its proposals. Each driver returns
         * immediately for a kind that is not its own. Skip publishing if draft CPU-tail lost rows. */
        if (!draft_rows_lost) {
            st = block_drafting() ? finish_block_drafter(so) : finish_serial_drafter(so);
            if (st < 0) return fail_loop(st);
        }
```

merged `b83ae04a` lines 2617–2622:

```cpp
        /* The drafter for the next step already ran on the card; what remains is to check its
         * acceptance against the host's and publish its proposals. Each driver returns
        if (!draft_rows_lost) {
            st = block_drafting() ? finish_block_drafter(so) : finish_serial_drafter(so);
            if (st < 0) return fail_loop(st);
        }
        if (ph_on) phase_mark(PH_FINISH);
        /* --draft-depth-load: the step's time and tokens, for the rule's rate and prices. */
```

The missing line is the comment closer (`*/`): the next `*/` in the file is the end of the
`/* --draft-depth-load: … */` comment, so the `if (!draft_rows_lost) { … }` block is inside the comment.
RC8 (`ad249f94`) had the comment closed two lines earlier (`Each driver returns\n * immediately for a kind
that is not its own. */`) and no `if (!draft_rows_lost)` wrapper; the merge took upstream's new line but
dropped its continuation. Evidence from an instrumented build: `block_end()` had zero invocations across
the 3-probe run, and `block_begin` printed `#1 prefill ctx=0 lo=0 reach=1`, then `#2 ctx=25 ntok=4
nextlo=26 lo=25 reach=0` (with `draft_hi=0`). With `block_end` dead, the sequence never acquires a nonzero
`draft_hi`, so the hole floor (`ctx_len`) sticks on every step; reach requires
`next_lo − 129 + 1 ≥ ctx_len`, with `next_lo = ctx_len + 1` → always false.

Why 117's C log showed some fast early HE requests and then a flat ~34: prompt-lookup (`draft-hybrid`)
proposals can be published on the plan path without the block finish pass, so requests with a repeated
prompt n-gram still got some accepted drafts; the block head's own proposals never landed (only the
prefill step had `lo=0`, hence the 9 draft tokens total, 0 accepted). Not a kernel-timing change.

No other merge-resolution comment swallow was found by a block-comment scan of the changed C++ files
(4 candidate regions checked: `abi/rad_runtime.h`, `core/mm/align.cpp`, `plugin/spechub/rad_mtp_traversal.h`
are ordinary multi-line comments).

## 3. Fix (minimal, both sides kept)

`core/engine.cpp` — restore the upstream continuation line (`13e1c0a8`):

```
core/engine.cpp | 1 +
```

- Built in `~/ai/src/radiance-214`: `cmake --build build -j8 --target radiance` 4.9 s (scheduler.cpp,
  engine.cpp, engine_draft.cpp recompiled); the prior `/* within block comment` warning is gone.

## 4. Post-fix measurements (M5U `:8011`, 4-slot config)

- Decode ×3: C-fix **66.69 / 48.09 / 65.38** vs A fresh **66.71 / 47.97 / 65.27** → mean 60.05 vs 59.98
  (within noise, code48 +0.0 %). Code/prose md5 match A; pre-fix prose drift (`f74817c9…`) is gone.
- Metrics after the 3 probes: `engine_steps_decode_total 57`, `decode_rows_unspeculated_total 0`,
  `draft_tokens_total 171`, `draft_accepted_total 87`, `draft_reach_declined_steps_total 0` — **identical
  to A**.
- 10 further sequential long-prompt requests (89-tok prompt, 96-tok gen): decode 63.4–71.7 tok/s every
  request, cumulative `draft_accepted 714 / draft_tokens 1176`, 0 unspeculated rows — spec stays alive
  after the fix.
- Quality (HE / GSM, full sets greedy via `/home/don/llms/research/llm_benchmarks` venv):
  HE **159/164** (0.9695) — equal to A's 159, +1 over 117's C 158; GSM **197/200** (0.985) — equal to A's 197,
  +1 over 117's C 196. Both full sets pass the ±2 gate bar (157 / 195); quality holds exactly.
- Prefill 32k/64k (`~/m178/run178_perf.py`, 3 reps per depth, fresh nonce prompts, greedy 4): 32k
  **3421.7 tok/s** (3424.5 / 3420.2 / 3420.4) = +0.29 % vs A 3411.9 and +0.04 % vs 117's C 3420.4; 64k
  **3374.9 tok/s** (3367.0 / 3377.1 / 3380.7) = +0.60 % vs A 3354.8 and −0.04 % vs 117's C 3376.2.
  All 6 content md5s identical to 117's 32k/64k list (`b4892c85… / 907bb764… / 757acf6a…` and
  `78e17829… / 61b29cd3… / a4a09a32…`). Prefill holds; only the decode drafter path changed.

## 5. Verdict / promote

- **PROMOTE.** Decode is back within noise of A (code48 66.69 vs 66.71 tok/s = +0.0 %; 3-rep mean 60.05
  vs 59.98; cf. 117's C 34.1), quality holds exactly (HE 159 = A 159, GSM 197 = A 197), prefill holds
  (+0.29 % @32k, +0.60 % @64k, all md5s identical) and the draft metrics match A (57 steps / 0
  unspeculated / 171 drafts / 87 accepted / 0 reach-declined).
- **Installed + daily:** `scripts/mac/mac-build.sh` synced this tree into `~/ai/src/radiance-mac` and
  rebuilt host-only there (cmake + make -j8; 0 errors, 0 `/* within block comment` warnings; binary sha256
  `d8f5c2d6…`, kernels re-emitted 13:16–13:17 incl. `spechub.so` 88104 B matching 214). Daily restarted via
  `cd ~/ai/src/radiance-mac && nohup ./scripts/mac/serve-mac-daily.sh > /tmp/mac118-daily-restore.log 2>&1 &`
  → pid 13336 (script) / **13347** `~/ai/src/radiance-mac/build/bin/radiance --config /var/...radiance-mac-daily.*`;
  `:8000` HTTP 200 `/v1/models`, log `DeepSeek-V4.1-Flash: ready`, `loaded on card(s) 0 in 16.0 s,
  holding 164.80 GiB`, `server: listening on http://0.0.0.0:8000 (36 threads, up to 128)`; post-promote
  `mac117_dec.py` on `:8000` = 66.71 / 47.99 / 65.23 tok/s, md5 `6634a865…` / `abed76b4…` / `6634a865…`.
- **AMD `:8010` untouched and UP** (HTTP 200 before/after); no daily stopped except the test window.
- **Branch pushed**, **`main` fast-forwarded** to this docs tip (no `-f`).
- **Harbor gate:** code commit `13e1c0a8` PASS `c72e60fff2d4dbc5` (`radiance-1214-hip --repo <worktree>`,
  configure + full HIP build, build 812.7 s); docs follow-up `28b7274a` PASS `312b3adf88c23a5b` (1.0 s
  configure + no-op build; docs-only). No code edits after `13e1c0a8`.
