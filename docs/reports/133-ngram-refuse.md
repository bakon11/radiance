# 133 — `ref_ngram_ids` refuses a live verify step at M=3 (engine stops on a 226k request)

**Result:** the refusal was `ref_ngram_ids`'s last data refusal, the negative-`num_accepted` check
(`libref/ref_ngram.cpp`, `RAD_E_INVAL`). The daily's q=3 verify step (`{heads=24 ngram=4 eos=2
M=6144}`, operands `{i32[3] i32[4,1,8] i32[2] i64[4] i64[24] i64[24] i32[1] i32[1] i32[1]
i32[3,24] null}`) passes every geometry and window check: ctx=3, per=8, W=8, M=3, n_seq=1, cu [0,3]
(write window `ctx-1+3 = 5 <= 8`), ids 72 = M*heads. `num_accepted` was outside `>= 0` (the engine
hands the op `batch->num_accepted`: `StepSlot::n_acc` on a card-staged row via `ADV_TRUNK`, else the
staged `e.n_accepted`). 125 mapped 0 to offset 0 and clamped `o` to `W-ctx`; the fix drops the
negative refusal so any `num_accepted <= 0` reads at offset 0 like 0 (the op is selected by geometry
alone, so a data refusal stops the engine). Repro test `op_ngram_ids_ds41_verify_m3` replays the
exact shapes with `num_accepted` -1, 0 and 1; it returns `invalid argument` on the old code and
passes with the fix (378 checks over 1 case). `ref_test` 186152 checks / 450 cases, 0 failed; host
fast suite 202/202. Code gate `364ccd7f4812815a` PASS on `e2438399` (citation commits are
docs-only); branch `night/133-ngram-refuse`; no merge.

## 1. The return that fired (operand map)

Live log (`~/ai/logs/radiance-mac.log:50216-50224`, Mac):

    E kernel ref_ngram_ids (libref, no tunables, host domain) refused op 'ngram_ids' at M=3
      [band M<=6144] geometry {heads=24 ngram=4 eos=2 M=6144} operands {i32[3] i32[4,1,8]
      i32[2] i64[4] i64[24] i64[24] i32[1] i32[1] i32[1] i32[3,24] null}: invalid argument;
      the step is aborted (a kernel that refuses at issue was selected wrongly)
    E step 171 failed: invalid argument -- the engine cannot continue

Geometry: `heads=24`, `ngram=4` → `ctx = 3`, `per = 24 / (4-1) = 8`, `eos=2`, band
`M<=6144`. Operand list, in `libref/ref_registry.cpp:484` schema order:

| # | operand | logged shape | value |
|---|---|---|---|
| 0 | `tok` | `i32[3]` | the verify step's 3 rows (`M = band_rows(3, 6144) = 3`) |
| 1 | `state` | `i32[4,1,8]` | 4 slots, `W = shape[last] = 8` (`conv_width - 1 + n_spec`) |
| 2 | `cu` | `i32[2]` | 1 sequence of 3: `[0, 3]`, `n_seq = 1` |
| 3 | `mult` | `i64[4]` | `ngram = 4` multipliers |
| 4 | `vocab_sizes` | `i64[24]` | `heads = 24`, positive |
| 5 | `offsets` | `i64[24]` | 24 prefix sums, non-negative |
| 6 | `cache_idx` | `i32[1]` | 1 slot index |
| 7 | `has_init` | `i32[1]` | 1 flag (warm window) |
| 8 | `num_accepted` | `i32[1]` | 1 signed value — negative (see below) |
| 9 | `ids` | `i32[3,24]` | 72 = `M * heads` |
| 10 | `ahead_ids` | `null` | `A = 0` |

Every `return RAD_E_*` in `ref_ngram_ids` against this call:

- `a->n_t < 10` → `RAD_E_INVAL`: n_t is the schema's 11 slots (ahead_ids null) → no.
- `!tok || !st || !cu || !mult || !vsz || !off_ || !ids` → `RAD_E_INVAL`: all seven logged
  non-null → no.
- `heads <= 0` → `RAD_E_SHAPE`: 24 → no.
- `M <= 0 || ngram < 2 || eos < 0` → `RAD_E_SHAPE`: M=3, ngram=4, eos=2 → no.
- `heads % (ngram - 1)` → `RAD_E_SHAPE`: 24 % 3 = 0 → no.
- `ngram > 8` → `RAD_E_UNSUPPORTED`: 4 → no.
- `numel(mult) < ngram || numel(vsz) < heads || numel(off_) < heads` → `RAD_E_SHAPE`: 4/24/24
  equal → no.
- `numel(ids) < M * heads` → `RAD_E_SHAPE`: 72 = 3 * 24 → no.
- `vsz[h] <= 0 || off[h] < 0` → `RAD_E_SHAPE`: checkpoint values positive → no.
- `n_seq <= 0` → `RAD_E_SHAPE`: numel(cu)-1 = 1 → no.
- `W < ctx` → `RAD_E_SHAPE`: 8 >= 3 → no.
- `num_accepted < 0` → **`RAD_E_INVAL` — fired.** `rad_strerror(RAD_E_INVAL)` is
  `"invalid argument"`, the status both in the refusal line and in `step 171 failed: invalid
  argument`; the two other `RAD_E_INVAL` returns are excluded by the logged operands.
- `bos < 0 || eot < bos || eot > M` → `RAD_E_SHAPE`: cu [0,3], M=3 → no.
- `nacc && eot > bos && ctx - 1 + (eot - bos) > W` → `RAD_E_SHAPE`: 2 + 3 = 5 <= 8 → no.

## 2. Live values (engine side)

`arch/deepseek41/deepseek41.cpp:3546-3550` issues the decode half (`Dn > 0`) as
`tok = brows(m.ctok, DT)`, `state = kv_cache(m.tok, l)`, `cu = praw(batch->cu_seqlens, I32, Dn+1)`,
the three checkpoint weights, `cache_idx = praw(kv_batch(batch, m.tok)->state_index, I32, Dn)`,
`has_init = praw(batch->ctx_lens, I32, Dn)`, `num_accepted = praw(batch->num_accepted, I32, Dn)`,
`ids = brows(L.ids, DT)`, `ahead_ids = RAD_NONE` — exactly the logged list. (The prefill half at
:3551 passes `RAD_NONE` for `num_accepted`, so this is the decode issue of a 1-sequence step.)

`RadBatch::num_accepted` (`core/sched/batch.cpp:1663`) points at the staged slab array
(`s.d_acc`, filled from `e.n_accepted` at `batch.cpp:1459`); for a card-staged (issued-ahead) row,
`step_advance(ADV_TRUNK)` overwrites it from `StepSlot::n_acc` (`core/sched/advance_impl.h:283`),
the one-based acceptance the previous verify's `ADV_ACCEPT` wrote (`advance_impl.h:175/193`,
`acc + 1`). A fresh slot starts zero (125's crash); `Scheduler::drop_card` only returns the card
index to the pool, it does not clear the slot. On this live step the signed `num_accepted` was
negative, outside the `>= 0` contract the op still refused.

125 (`docs/reports/125-scheduler-polish.md` §1) mapped `num_accepted = 0` to read offset 0 and
clamped `num_accepted - 1` to `W - ctx`, but kept `num_accepted < 0` as `RAD_E_INVAL`
("negative num_accepted is a caller bug"). `ref_ngram_ids` is the host fallback (`ref_registry.cpp:484`,
priority 0, selected by geometry only, `--debug-accept-reference-kernels` on the Mac daily), so any
data value outside that range is fatal: the refusal aborts the issue, the step fails, and the
engine stops (`core/runtime/issue.cpp:1550`, `core/engine.cpp:2191`).

## 3. Fix and repro

- `libref/ref_ngram.cpp`: removed the `num_accepted < 0` refusal. `read_off` already computes
  `o = num_accepted - 1; if (o < 0) o = 0; if (o + ctx > W) o = W - ctx;`, so every signed
  `num_accepted` now reads the window the same way 0 does: offset 0 (nothing committed yet), never
  refusing the step. The window-write refusal `ctx - 1 + (eot - bos) > W` stays (125's
  `ngram_window_follows_the_committed_history` pins it); no other check changed.
- `tests/ref_test.cpp` `op_ngram_ids_ds41_verify_m3`: the exact live geometry — heads 24 / ngram 4
  / eos 2, state `[4,1,8]` on slot 2, `cu [2]` one sequence of 3 tokens, `mult [4]`,
  `vsz`/`offsets [24]`, `cache_idx`/`has_init`/`num_accepted` `[1]`, `ids [3,24]`, `ahead_ids`
  absent. Runs `num_accepted` -1, 0 and 1 against the same window: all succeed, every id matches
  the hand hash formula, all three produce the same rows, and the shifted write-back
  (`prev[1..2]` then the 3 tokens) is checked. Old code: `invalid argument` (`RAD_E_INVAL`) on
  -1; fixed: 378 checks over 1 case green.
- Host runs (this worktree): `ref_test` 186152 checks over 450 cases, 0 failed; fast suite 202/202
  after the known ccache `__FILE__` rebuild (`text_test`/`quant_test`/`recipe_test` objects with
  `CCACHE_DISABLE=1`).

## 4. Gate / notes

- Gate: code gate **`364ccd7f4812815a` PASS** on `e2438399` (56.0 s: build-host 22.2 s / 202 tests,
  build-mac 33.7 s, smoke-mac 0.1 s). A first attempt (`7a19378123dab90f`) passed but the Mac's
  persisted `build/` still had 132's newer `ref_ngram.cpp.o` / `libref.so` (mtime newer than the
  `rsync -a` source), so make skipped the file; touching `libref/ref_ngram.cpp` and
  `tests/ref_test.cpp` (same content) and re-gating rebuilt `libref.so` at 14:52:45 and the Mac's
  `build/tests/ref_test`; its `op_ngram_ids_ds41_verify_m3` passes on the Mac-built libref
  (378 checks, 0.19 s). `build/bin/radiance` was relinked (`rm -f build/bin/radiance && make -C
  build -j8 radiance`, 14:53:49) and `--help` still passes.
- Mac `:8000` daily: never killed by this slice (the pid 5991 process had already exited on the
  step-171 stop); the lab brought it back up on pid 24258 at 14:52:30 during our Mac build, ready
  at 14:52:44 holding 157.65 GiB a card, `/v1/models` 200 at 14:55. The fix is host-only (`libref`), no
  `:8020` serve needed, no ABI/kernel/config change. The live log's two in-flight requests both
  ended with `finish=error` after step 171 failed — `chatcmpl-2c646b27…` (226 579 tok, cache
  116 736, gen 131) and `chatcmpl-64218de6…` (26 519 tok, 35 tools, gen 0) — then `E model
  DeepSeek-V4.1-Flash: stopping: the step loop failed with invalid argument`.
- Files: `libref/ref_ngram.cpp`, `tests/ref_test.cpp`, `docs/reports/133-ngram-refuse.md`,
  `tasks/133-ngram-refuse.md`, `MEMORY.md`. Branch `night/133-ngram-refuse`; no merge.
- Follow-up (not changed here): `libavx/avx_misc.cpp` `AVX_KERNEL(ngram_ids)` still carries the
  pre-125 rule (`o < 0 → RAD_E_INVAL`, `o + ctx > W → RAD_E_SHAPE`) and `ref_ple.cpp`'s
  `depthwise_causal_conv` the same `off < 0` refusal 125 noted; neither is on the Mac daily's
  kernel list (`libr4d,libref,spechub`).
