# 125 — scheduler policy on the fixed indexer + `index_score` grid.y + `ngram_ids` M=6 crash

**Result:** the daily crash is the libref `ngram_ids` host op refusing *data* its geometry admits:
the engine hands `num_accepted` values the op's window checks rejected (`0` after a fresh
`StepSlot::n_acc`, and `1 + M` — one past the deepest ctx-deep offset — on the verify that kept
every row: the `M=6` step that killed the daily, and a second `M=2` `invalid argument` crash at
step 83 in the same log). `ref_ngram_ids` now reads `num_accepted` 0 as offset 0 and clamps the
read offset to `W - ctx` instead of refusing the step (the window-write check stays: a verify of
`1 + n_spec` rows fills the window exactly, `ctx - 1 + M = W`). Test rows: `op_ngram_ids`'s new
`op_ngram_ids_ds41_verify_window` covers the daily's `{heads=24 ngram=4 eos=2 M=6}` geometry at
`num_accepted` 6, 0 and 7, plus a general `M=7` row against the window the shape hook sizes for
it (775 checks). `index_score` now splits each row's reach over `grid.y` for prefill rows too
(`parts = clamp(2048/M, 1, 8)`: 8 for the prefill run's 256-row plane, same 8 as before for
decode): Metal row bench M=256 **5.57→4.73 ms @22k, 25.5→20.8 ms @112k (−15 % / −18 %)**,
bit-equal single group vs 8 parts (diff 0). `--prefill-interleave auto` floors to **1** decode-only
step while a decoder waits (`interleave_steps_for`; `sched_test` updated: auto with a decode step
dearer than a quarter of a chunk holds `CDCDCDCD`, 4 held steps). Engine (`:8020`, fresh serve,
chunk 3072): single 22k **TTFT 17.7 s, 36.1 tok/s, 2.16 tok/step, step 59.8 ms**; 112k **TTFT
95.8 s, 43.8 tok/s, 3.06 tok/step, step 68.0 ms**; 4×22k and the `busy-prefill-chunk` 3072 vs
6144 A/B below. Gate `e8c1446edfcf0093` PASS on code (`02026992`); report gate below; branch
`night/125-scheduler-polish`; no merge.

## 1. `ngram_ids` M=6 crash (daily step 141)

- Crash 1 (`~/ai/logs/radiance-mac.log:44264`): `ref_ngram_ids` refused `ngram_ids` at `M=6`
  `{heads=24 ngram=4 eos=2 M=6144}` with operands `{i32[6] i32[4,1,8] i32[2] i64[4] i64[24]
  i64[24] i32[1] i32[1] i32[1] i32[6,24] null}` — `shape this kernel does not serve`
  (`RAD_E_SHAPE`). The state window is `conv_slots = conv_width - 1 + n_spec = 8`; `ctx = 3`;
  `ctx - 1 + 6 = 8 = W` (so the window-write check passes: the geometry is exactly full).
- Crash 2 (`radiance-mac.log:46214`, same boot family): M=2, `invalid argument` (`RAD_E_INVAL`)
  — `o = num_accepted - 1 < 0`, i.e. the engine passed `num_accepted = 0`
  (`StepSlot::n_acc` initial zero; an ahead step reads the card's `S.n_acc` before any sampled
  step wrote it).
- Both refuse data inside the geometry: `num_accepted` 0 (offset 0) and `num_accepted = M + 1`
  (a verify that kept every row reports `acc + 1 = 7`, one past `o + ctx <= W`'s last offset
  `W - ctx = 5`). The engine's window sizing is unchanged and exact for `M = 1 + n_spec`.
- Fix (`libref/ref_ngram.cpp`): `read_off()` maps `num_accepted` 0 to offset 0 and clamps
  `o` to `W - ctx`; a negative `num_accepted` is still `RAD_E_INVAL`, and the window-write
  refusal `ctx - 1 + (eot - bos) > W` stays (`tests/ref_test.cpp`
  `ngram_window_follows_the_committed_history` pins it: a too-shallow window is refused, not
  truncated). The window write loops are bounded by `W` so a clipped read cannot write past it.
- Tests (`tests/ref_test.cpp`): `op_ngram_ids_ds41_verify_window` — the daily geometry
  (heads 24 / ngram 4 / eos 2, window `[4,1,8]`, M=6, `num_accepted` 6) asserts every id row
  against the hand formula and the shifted write-back; `num_accepted` 0 reads at offset 0 and
  7 clamps to the window edge (both equal to the 5-offset case); a general `M=7` row against
  the shape hook's `ctx - 1 + M = 9` window. `ref_test` on the Mac geometry equivalent: 775
  checks over 2 cases, 0 failed (`build-host` gate `ref_test` green; smoke-mac ok).

## 2. `index_score` grid.y for prefill rows

`libr4d/r4d_ds41_attn_metal.mm` `index_score_m`: `parts = clamp(2048 / M, 1, 8)` for every
`row_part` run (the first version gated it on `row_part <= 0` and left the p≥1 prefill runs at
`grid.y = 1`; the review fix `54817c03` removed the guard). The kernel already writes every column from one part and fills the
`-inf` tail only at `row.y == 0`, so the score is the single-group kernel's bit for bit.

Row bench on the Mac (`~/m125/bench_score`, the tree's `r4d_ds41_attn.metal`, M=256 prefill rows,
H=32, dim=128, kf8, cbs=1, `row_part` 0; median-in-binary of warm dispatch; same kernel in both
slots so `old` = grid.y 1 and `new` = grid.y 8):

| width | grid.y=1 ms | grid.y=8 ms | gain | diff vs grid.y=1 |
|---:|---:|---:|---:|---:|
| 22 147 | 5.570 | 4.726 | 1.18× | (same kernel, one-part columns: bit-equal by construction; gy=1 parts=1 diff 0/5 669 632) |
| 112 849 | 25.515 | 20.806 | 1.23× | " |

Decode shape (M=6, same bench): 22k 0.408 ms, 112k 3.04 ms per call (parts 8 as before).
kbench `rec74 --op index`: 10/10 exact, diff 0.000, on the rebuilt Mac tree.

**Review fix 2 (`54817c03`, guard removal):** bench `~/m125/bench_score2` (same tree kernel, `M=256`, `ctx 22 147`, `parts 8`), old = `parts 1`/`grid.y 1` vs new = `parts 8`/`grid.y 8`, `row0` = the p≥1 `row_part` offset:
`row0 0` 6.522→3.196 ms diff **0**/5 669 632; `row0 256` 4.382→3.198 ms diff 0; `row0 1024` 4.384→3.280 ms diff 0.
The post-change gate is `3fc337075f3649e9` PASS on `54817c03`.

## 3. Scheduler: `--prefill-interleave auto` floor

`core/sched/scheduler.cpp` `interleave_steps_for`: auto returns `max(1, n)` when a decoder waits
(both callers — `step()`'s arming and `encodes_done` — only ask while one does). A decode step
dearer than the share of a chunk (the live daily: 3 s step vs 9 s chunk) now gets one
decode-only step per mixed chunk instead of riding every chunk with one token.
- `sched_test`: `interleave_auto_fits_decode_steps_in_a_quarter_of_a_chunk_step` expects 1 for
  `(chunk 0.4 s, decode 0.2 s)`; `interleave_auto_holds_each_chunk_for_the_steps_its_costs_allow`
  expects `CDCDCDCD` / `steps_held 4` for the dear row (was `CCCCCCCC` / 0). 1022 checks, 11
  cases, 0 failed.
- A/B on `:8020` (fixed build): `auto:0.25` vs `1` (the fixed floor) on 4×22k — see table.

## 4. Engine table (`:8020`, fixed build, fresh serve per config, `temperature 0`)

Probe `~/m125_probe.py` (the 124 script, rotated `long24k.txt` slices, cache 0 per row, 96
tokens single, 64/stream on 4×22k, `max_tokens 96`; `tok/step` and step ms from `/metrics`
`decode_tokens_total / steps_decode`, `step_seconds_decode_total / steps_decode`).

### Single rows — chunk 3072, `auto:0.25` (fresh serve, cache 0)

_config `busy-prefill-chunk 3072`, `auto:0.25` (fresh serve, cache 0 rows; `ttft`/`prefill ms` is
`prompt_ms` = admit→first token, `decode tok/s` = `timings.predicted_per_second`, `step ms` and
`tok/step` from `/metrics` decode counters):_

| row | prompt_n | TTFT s | prefill tok/s | decode tok/s | tok/step | decode step ms | draft acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| single 22k | 22 144 | 17.74 | 1 249 | **36.1** | 2.16 | **59.8** | 51/136 |
| single 30k | 30 464 | 22.33 | 1 364 | **51.7** | 3.17 | **61.3** | 65/104 |
| single 112k | 112 822 | 95.80 | 1 178 | **43.8** | 3.06 | **68.0** | 66/104 |

(124's fixed build on the same prompts: 22k 18.36 s / 70.4 ms, 30k 22.79 / 72.2, 112k 97.94 /
80.9: `index_score`'s grid.y split and the run-to-run acceptance are inside these rows; decode
tok/s moves with draft acceptance as in 124.)

_config A = `busy-prefill-chunk 3072`, `prefill-interleave auto:0.25` (the new floor); `decode
tok/s` is per stream; `held` = `engine_steps_held_total` delta; `mixed ms` = the mixed step time; `acc` = draft accepted / drafted:_

| row (config A) | prompt_n | TTFT s | prefill tok/s | decode tok/s | tok/step | step ms | mixed ms | held | acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 22k beside 112k prefill: 22k | 22 079 | 52.3 | 448 | **9.4** | 2.84 | 60.4 | 4 934 | 45 | 80/146 |
| 22k beside 112k prefill: 112k | 112 841 | 131.4 | 859 | **36.9** | 2.74 | 61.6 | 4 947 | 45 | 18/39 |
| 4×22k stream 0 | 22 078 | 44.9 | 285 | **4.5** | 2.46 | 63.0 | 5 726 | 26 | 36/84 |
| 4×22k stream 1 | 22 208 | 81.7 | 265 | **23.3** | 2.67 | 63.1 | 5 437 | 48 | 41/77 |
| 4×22k stream 2 | 22 198 | 87.5 | 265 | **21.3** | 2.97 | 67.8 | 4 794 | 64 | 44/78 |
| 4×22k stream 3 | 22 070 | 89.7 | 256 | **41.4** | 3.11 | 66.9 | 4 794 | 64 | 45/67 |

`steps_held` is no longer 0 anywhere a decoder waits (124's auto floored to 0: the live daily sat
at `engine_steps_held_total 0`). 124's fixed build read 22k-beside-112k 7.08 tok/s and 4×22k
4.41/9.97/25.11/31.34 — the chunk A/B and the floor A/B below are the same-window comparison.

### `busy-prefill-chunk` 3072 vs 6144 (`auto:0.25`)

Single rows (fresh serve each; `prefill tok/s` = prompt_n / prompt_ms):

| single row | chunk 3072 | chunk 6144 |
|---|---:|---:|
| 22k TTFT s | 17.74 | 17.34 |
| 22k decode step ms / tok/step | 59.8 / 2.16 | 60.8 / 3.20 |
| 22k prefill tok/s | 1 249 | 1 277 |
| 112k TTFT s | 95.80 | 95.84 |
| 112k decode step ms / tok/step | 68.0 / 3.06 | 68.5 / 3.56 |
| 112k prefill tok/s | 1 178 | 1 178 |

No win on the single rows (TTFT and step within noise; `tok/s` moves with accepted drafts,
51/136 vs 66/106 and 66/104 vs 69/95). The 6144 concurrent pair died on `E rank 0: taking the
arena back from the expert slab for a 6132-token step: device error` (6144's half chunk is a
6 132-token mixed step reclaiming the arena from the expert slab — a device-side failure
unrelated to this diff; the 4×22k rows after it got 500/503). **Keep `busy-prefill-chunk 3072`**
(the daily config is unchanged); 6144 has no measured upside and the 6132-token mixed step
failed once.

### `auto` (new floor) vs fixed `--prefill-interleave 1` (chunk 3072)

| row | auto:0.25 | fixed 1 |
|---|---:|---:|
| 22k beside 112k: 22k decode tok/s | **9.4** | 1.2 |
| 22k beside 112k: mixed steps / held | 3 / 45 | 27 / 26 |
| 22k beside 112k: decode step ms / tok/step | 60.4 / 2.84 | 83.8 / 4.26 |
| 22k beside 112k: 112k TTFT s | **131.4** | 160.1 |
| 4×22k per-stream decode tok/s | **4.5 / 23.3 / 21.3 / 41.4** | 1.4 / 5.6 / 9.9 / 13.8 |
| 4×22k held / decode step ms | 26/48/64/64 / 63–68 | 9 / 190–196 |

Auto wins both shapes: fixed `1` holds only one decode-only step per chunk, so a decoder still
rides the 27 mixed chunk steps (and the long-ctx decode step stretches to 84–190 ms); auto's
measured count (`~0.25 · chunk / decode`) holds 45–64 steps. The `max(1, n)` floor only binds
when a decode step costs more than the share of a chunk (the live daily's 3 s step against a
9 s chunk: `floor(0.25·9/3) = 0`); both measured shapes here have cheap decode steps, so the
floor is a guard for that shape, and `sched_test` pins it (`auto` at chunk 0.4 s / decode 0.2 s
→ 1, `CDCDCDCD`, 4 held).

## Recommendation / follow-ups

- `ref_ple.cpp`'s `depthwise_causal_conv` has the same `off < 0 → RAD_E_INVAL` refusal as
  `ngram_ids` had; a model that puts a `ple_conv` after a fresh `StepSlot` (or on an ahead step
  with `n_acc` 0) would hit it the same way. Not changed here (DeepSeek does not issue it).
- `--busy-prefill-chunk`: 3072 vs 6144 table above; the daily config keeps 3072 unless the 6144
  row wins.
- No HIP/ABI change, no new op rows: `ref_ngram.cpp`, `tests/ref_test.cpp`,
  `tests/sched_test.cpp`, `core/sched/scheduler.cpp`, `libr4d/r4d_ds41_attn_metal.mm`.

## Gate / notes

- Code gate **`e8c1446edfcf0093` PASS** on `02026992` (94.3 s: build-host 33.4 s / 202 tests
  green after deleting the four ccache `__FILE__` quirk test objects and rebuilding with
  `CCACHE_DISABLE=1`, build-mac 60.4 s, smoke-mac 0.5 s).
- Report/task/MEMORY gate **`ca59d328a79285d0` PASS** on `b10cd9ef` (34.3 s: build-host 29.0 s,
  build-mac 5.2 s, smoke-mac 0.1 s); this digest line's gate **`8322a4e45cc5739a` PASS** on
  `ff49d475` (27.5 s); below.
- `:8020` only, fresh serve per row, killed after; `:8000` daily was restarted once during the
  run window (`scripts/mac/serve-mac-daily.sh 8000`, same daily yaml, `:8000/v1/models` 200 after)
  — the test serve's `pkill` pattern matched the daily's `--config` argv; TF parked; AMD
  `:8010` untouched. `deploy/mac/mac-daily.yaml` unchanged (api-key-env stays commented).
