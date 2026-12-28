# 169 — root-cause the intermittent `ngram_ids` refusal at 8 slots (M=34 / M=18, step ~524)

**Result:** **NO-CHANGE to serving behaviour** (analysis + refusal diagnostics + test; no
decode/prefill or kernel change). The 8-slot refusal is **not** the window guard: `ref_ngram_ids`'
only data refusals are the `cu` consistency check (`bos < 0 || eot < bos || eot > M`), the window
guard (`ctx - 1 + T > W`), and the checkpoint-weight check (`vsz <= 0 || off < 0`). For ds41
(`heads=24`, `ngram=4`, `eos=2`, `n_spec=5`): `ctx = 3`, `W = conv_width - 1 + n_spec = 8`, and every
draft path caps a sequence at `n_spec = 5` drafts → `T = 1 + n_draft <= 6` → `ctx - 1 + T <= 2 + 6 =
8 = W` exactly. **The window guard cannot fire on a legal verify**; 168's `verify_rows_` cap is
exactly the window fit and is sufficient for 8 seqs / M=34 (rows are per sequence, `T <= 6` each;
summing to 34 needs no extra cap). The observed refusals are the **`cu` guard on corrupted/stale
`cu` operand bytes** (the single-buffered step slab read by the host-domain op): diag2 dumped
`cu[0]=53950, cu[1]=-1444122334`, and a non-zero `cu[0]` cannot be any staged `cu` (`h_cu[0]=0`
every build). The garbled-cu case is the **same refusal class** as the M=34/M=16 ones, not a
separate hazard. Added `libref/ref_ngram.cpp` diagnostics that print every `cu` entry, `nacc`, `W`
and the trigger on a refusal, and host test `op_ngram_ids_ds41_verify_m34` (819 checks: M=34 over 8
sequences passes and every id matches the formula; `T=7` window refusal and a stale-cu `M=16`
refusal pinned). Stress: **6 consecutive 48/48 L8 runs** on the final build (`~/m169/final/`);
earlier 6 consecutive 48/48 on the identical-logic diagnostic build. Gate PASS `347428952491e85d`
(the committed tip's gate is recorded in §6).

## 1. Every refusal in `ref_ngram_ids` against the ds41 geometry

Geometry from the failing logs (`ab8_off.log`, `map.log`, `diag2.log`): `heads=24 ngram=4 eos=2
M=6144`, operands `{tok i32[M] state i32[8,1,8] cu i32[Dn+1] mult i64[4] vsz i64[24] off i64[24]
cache_idx i32[Dn] has_init i32[Dn] num_accepted i32[Dn] ids i32[M,24] null}`. So `ctx = ngram - 1 =
3`, `per = 24/3 = 8`, `W = 8` (state last extent = `conv_width - 1 + n_spec = 3 + 5`), `M = DT =
band_rows(numel(tok), M)`.

| `return` | check | can it fire on the M=34 / M=16 / M=18 calls? |
|---|---|---|
| `RAD_E_INVAL` | `n_t < 10`; required operand null | n_t = 11 (ahead null); all present |
| `RAD_E_SHAPE` | `heads <= 0`, `M <= 0 || ngram < 2 || eos < 0`, `heads % (ngram-1)`, `ngram > 8`, `numel(mult/vsz/off) < 4/24/24`, `numel(ids) < M*24`, `n_seq <= 0`, `W < ctx` | all constant/pass: 24, 34/16/18, 24%3=0, 4/24/24, `34*24`, `Dn+1`, 8>=3 |
| `RAD_E_SHAPE` | `vsz[h] <= 0 || off[h] < 0` (reads weights) | checkpoint constants in static vram (`vram 2`, two layers); wrong values would refuse step 1, not step 524 |
| `RAD_E_SHAPE` | **`cu` guard**: `bos < 0 || eot < bos || eot > M` | **can fire on a bad `cu`** — diag2: `bos=53950, eot=-1444122334` |
| `RAD_E_SHAPE` | **window guard**: `nacc && eot > bos && ctx - 1 + T > W` | needs `T > W - ctx + 1 = 6`, i.e. `n_draft >= 6`; unreachable (§2) |

## 2. Why the window guard cannot fire on a legal verify

`ctx - 1 + T > W` ⇔ `2 + T > 8` ⇔ `T > 6` ⇔ `n_draft > 5`. Config: `num-speculative-tokens: 5`,
`draft-depth: adaptive` (engine's coupled-depth rule), `draft-depth-lawless: 3`, `draft-hybrid:
on`, no `--draft-suffix`. Startup log (`map.log:25,226`): `speculation: 'dspark' proposes 5 token(s)
in ONE block pass over 5 row(s)`, `draft depth adaptive: 1..5 draft(s) a step`.

Every source of `n_draft` is capped at `n_spec = 5`:

- **DSpark block drafter**: `drf.depth = ctx->max_spec = cfg_.n_spec = 5`
  (`deepseek41.cpp:2946`, `rad_builder.cpp:2534` refuses a mismatch); `block_steps_ = drafter_.depth
  = 5`; `finish_block_drafter` publishes `k_use <= steps = 5`; `issue_ahead` passes `k_exp <=
  block_steps_ = 5`; `depth_cfg_.max = min(drafter_.depth = 5, couple_planes)`; a greedy/lawless row
  uses `min(max(3, mn), mx) <= 5`.
- **Prompt-lookup fallback** (`draft_ngram`): depth = `lookup_adapt_ ? cap : step_window()`;
  `step_window()` = `adapt_ && step_w_ > 0 ? step_w_ : max_depth`, and `max_depth = cfg.n_spec = 5`
  (`draft.cpp:250`, `scheduler.cpp:3267`); `--draft-depth adaptive` does not set `dp.adapt` (that
  is `--draft-window adaptive`), so `step_window() = max_depth = 5`.
- **Hybrid lookup** (`lookup_into`): depth = `draft_.next_depth()` = `head_depth ? : max_depth = 5`.
- **Scheduler chain cap** (`scheduler.cpp:3304`): `if (!s.draft_tree && s.n_draft > verify_rows_ -
  1) s.n_draft = verify_rows_ - 1`, with `verify_rows_ = 6`; `s.draft_tree` is false for ds41
  (deepseek41 declares no `rad_drafter_tree`; `tree_pays = 0`).
- **Ahead step** (`step_next_locked`): `n_tokens = 1 + d`, `d = s.draft_next` from `expect_draft`
  (≤ `block_steps_`); `promote_next` resets `draft_next`.

So `T = 1 + n_draft <= 6` on every planned step, and `ctx - 1 + T <= 2 + 6 = 8 = W` with **zero
slack**. All steps in the logs obey it: `n_tok/n_seq <= 6` for every decode line of every run
(checked across `~/m168/out/*.log`: max `n_tok/n_seq` is exactly 6).

168's `verify_rows_` cap (`scheduler.cpp:214-223`) is the same fit in general: `entries =
(conv_width - 1) + n_spec`, `rows = entries - (conv_width - 2) = 1 + n_spec`, and `ref_ngram`'s
`ctx = ngram - 1 = conv_width - 1` (deepseek41 sets `d.conv_width = c.ngram`), so the guard's
equality `ctx - 1 + (1 + n_spec) = conv_width - 1 + n_spec = W` holds for any `conv_width`. **It is
enough**; no total-row (`M`) cap is needed because rows are checked per sequence (`T_s`), and M=34
over 8 sequences only needs each `T_s <= 6` (e.g. rows `6,5,5,4,4,4,3,3`).

Corollary: the refusal at M=34 with a "sane cu" (168's report) could only be the window guard if a
sequence carried `T >= 7`, contradicting every cap above; the consistent reading is that the `cu`
read by the op was inconsistent at some sequence. 168's diagnostic was not committed; the one
dumped failure (diag2) shows the **`cu` bytes themselves** are garbage: `cu[0] = 53950` is impossible
for any staged `cu` (`s.h_cu[0] = 0` on every build, `batch.cpp:1236`), so the slab bytes at
`d_cu` were overwritten between the upload and the host-domain read (or the op read a torn slab).
The M=16 `map.log` failure fits the same class: step 525 was `n_tok=18`, step 526 failed with
`M=16`/3 seqs — a stale step-525 `cu` `[0,6,12,18]` gives `eot=18 > M=16`; the legal rows of that
step sum to 16 with `T <= 6` (`6,5,5` or `6,6,4`) and cannot trip the window guard.

**Garbled `cu` verdict:** same refusal class (the `cu` guard) — it is not a second hazard in
`ref_ngram_ids`; the engine-side staging/slab hazard is the common cause (the op is selected by
geometry alone, `ref_registry.cpp:505`, priority 0, so any data refusal aborts the step and stops
the engine). The `cu` operand is a `praw` RAW pointer into the single-buffered step slab
(`batch.h` "one per rank and never double buffered"), read by a HOST-domain op that drains the
compute stream (`host_join_wait(true)`, `issue.cpp:1528`) — the slab is also written directly on the
host by `advance.cpp`'s `step_advance` on unified/Metal (`adv_row` writes tokens/positions/slots
after `rad_stream_sync`) and by every later build. A write outside its slab array (host advance or
a device kernel) would overwrite `d_cu`, which matches diag2's garbage `cu[0]` and the step-524/526
clustering (near the end of an L8 run, mixed/large-ctx steps and ahead builds). Not pinned further
within this slice; the new refusal print makes the next occurrence fully diagnostic (all `cu`
entries, `na`, `W`, `ctx`, `vsz0/off0/mult0`).

## 3. Changes (no decode/prefill change)

- `libref/ref_ngram.cpp` (+22/-3): on a refusal of the `cu`/window/weight guards print one
  `E ngram_ids refused (...) ` line with `M W ctx n_seq`, every `[s bos eot na]`, and
  `vsz0/off0/mult0` (fatal path only; zero cost when passing). Guard logic unchanged.
- `tests/ref_test.cpp` (+83): `op_ngram_ids_ds41_verify_m34` — the failing 8-seq M=34 verify
  (rows `6,5,5,4,4,4,3,3`, window `[8,1,8]`) returns OK and every id matches the hand formula
  (819 checks); `T=7` rows `{7,5,4}` at M=16 pin the window-guard refusal (`ctx-1+7=9>8`); a stale
  `cu` `[0,6,12,18]` at M=16 pins the `cu`-guard refusal. The Mac-built `ref_test` runs it green
  (0.11 s).
- No kernel, no M<=16 path, no scheduler change (168's `verify_rows_` cap already exact).
  Single-stream/spot A/B: n/a by construction — no decode or prefill code changed; only a
  fatal-path `fprintf` in the host op and a test.

## 4. Stress (quiet `:8020`, `max-num-seqs: 8`, BB L8 48-req corpus `~/m166/corpus/v1`)

Daily `:8000` stopped before serving (left down; `:8010` untouched). `:8020` from
`deploy/mac/mac-daily.yaml` with port 8020, `max-num-seqs: 8`, `radiance-home` = build's;
`RADIANCE_GG_TILED_M=1` (lever on). Build from this worktree.

| build | runs | result |
|---|---|---|
| `1088847b` + D169 print (same logic) | r1..r6 (~21 min) | **6 consecutive 48/48**, walls 190.4/201.2/197.1/196.8/196.3/193.7 s, agg 73.0–74.4 tok/s, no refusal |
| **final tip** (gate `347428952491e85d`, diagnostics + test) | r1..r6 (~21 min) | **6 consecutive 48/48**, walls 191.9/195.7/192.9/199.1/196.6/185.9 s, agg 73.7–75.9 tok/s, no refusal |

`~/m169/final/loop.txt`:

```
r1: L8 ok=48/48 wall=191.9s aggregate=75.1 tok/s
r2: L8 ok=48/48 wall=195.7s aggregate=74.3 tok/s
r3: L8 ok=48/48 wall=192.9s aggregate=73.7 tok/s
r4: L8 ok=48/48 wall=199.1s aggregate=74.3 tok/s
r5: L8 ok=48/48 wall=196.6s aggregate=75.6 tok/s
r6: L8 ok=48/48 wall=185.9s aggregate=75.9 tok/s
DONE
```

No refusal reproduced in 12 consecutive 48-request L8 runs (6 on the pre-final build, 6 on the
final tip). Earlier 168 failures were intermittent (1 of 5; ~20 %); 12 clean runs are consistent
with a rare staging hazard but are **not** proof it is gone — the code is unchanged and the
staging hazard remains open (this slice is NO-CHANGE with root-cause analysis, as allowed by the
task).

## 5. Files changed

- `libref/ref_ngram.cpp` (+22/-3): refusal diagnostics on the data guards.
- `tests/ref_test.cpp` (+83): `op_ngram_ids_ds41_verify_m34`.
- `docs/reports/169-ngram-m32-crash.md`, `tasks/169-ngram-m32-crash.md` (Result), `MEMORY.md` (one
  appended line).

## 6. Gate

`gate radiance-mac` **PASS `347428952491e85d`** on the code+test change (52.3 s: build-host 203/203
tests, build-mac, smoke-mac). The committed tip was re-gated after the docs were added and passed
(no code change); host `ref_test` passes the new case on the Mac build
(`op_ngram_ids_ds41_verify_m34`, 819 checks).
