# 103 — Prefill ≥ 1000: one-chunk prompt (kill the 2304 + 16 + 17 split)

**Result:** the doc prompt (2337 tokens) now runs in **one chunk** (`step 0: 2337 tok /
1 seq`). The split was `ChunkGeometry::window_tail` (linear state + trunk sliding
window + prefix cache + interval): `Scheduler::tail_checkpoint` returned the
window-margin floor `(target - max(Q,16))/Q*Q` for `window_tail` too, so `plan_chunk`
cut the prompt at the window tail (2320) and the chat history end (2335 → 2304);
`hist_cut` pre-empted the tail cut, yielding 2304 + 16 + 17. `tail_checkpoint` now keeps
the low `kWindowSnapshotMin` floor for `window_ckpt` (window-only: snapshot rides inside
the chunk) and applies nearest's linear tail rule to `window_tail` (`t > I` and a quarter
interval over the interval checkpoint; below the first interval no tail cut, so a prompt
that fits one chunk runs whole). Paired quiet warm battery (`~/m103/warm/pair103.log`,
after 220 GiB demote touch; TF `tensorfold:requests_running` 0 pre/mid/end, sampled max 0,
`:8020` killed): base `b1` held 148.74/336.08 GiB doc **2337/2952.12 ms = 791.63 tok/s**,
predicted 128/3402.06 ms; slice `s1` held 149.33/335.49 **2337/2599.13 ms = 899.14 tok/s**
(−352.99 ms, −11.96 %), predicted 128/3208.01 ms. Five contents unchanged (m90); doc text
drifts with the one-chunk MoE batching: base `394/45578d2c` → slice **393/`1ac81e4f`**
(deterministic across slice `s1`/`s1b`, re-baselined). Tail share before the change:
profile step deltas show the two tail chunks cost ~229 ms of MoE (main 976.4 ms, tails
113.7 + ~115 ms = ~19 % of doc-prefill MoE; 102 warm profile 937.3 vs 98.2 + ~108 ms =
~18 %). kbench as 102: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56,
rec91c_attn 144/144, rec74 29/30 + index 10/10, rec93b_prefill 16/16, rec97_nax_i8 4/4.
Code commit `144e6f97` gate **`90d0206cf6c23104` PASS**; report/task/MEMORY commit final
gate digest cited by the following citation commit. Branch `night/103-prefill-onechunk`
(base `night/102-prefill-embed-scatter` @ `631b3fa8`); no merge. Stretch ≥850 met
(899.14); ≥1000 missed.

## The split rule (found, not guessed)

Mac daily config (`~/m101f/snap/mac-daily.yaml`): `max-num-batched-tokens: 6144`,
`busy-prefill-chunk: 3072`, `prefill-staging: off`, `prefix-resume: nearest`,
`checkpoint-interval: 12288`, `max-seqs: 4`. Startup line:
`chunk geometry: quantum 16 (attn block 16, state chunk 1), checkpoint interval 12288,
max_tok 6144 -> prefill chunks of at most 6144`; `checkpoint slots: auto: 36 linear-state
+ sliding-window snapshot(s)`; `prefix cache: a trunk layer's windowed group is not
prefix-cached -- a hit resumes from a window snapshot (a checkpoint slot)`.

So `prefill_shared_tok` = 6144 (span 1) and the budget never cuts 2337; `busy_cap` only
applies to a shared step. The split is the **checkpoint geometry**:

- `ChunkGeometry::window_tail = has_linear && has_window && prefix_cache &&
  checkpoint_interval > 0` (`core/sched/geometry.cpp:154`) is true for DS41 (linear state
  beside the trunk window).
- `Scheduler::tail_checkpoint` (`core/sched/scheduler.cpp:1907`, before this slice) used
  the window rule `t = (target - max(Q,16))/Q*Q; return t >= min(I, kWindowSnapshotMin)
  ? t : -1` for both `window_ckpt` and `window_tail`.
- `plan_chunk` (nearest): `wtail = tail_checkpoint(2337)` = (2337−16)/16·16 = **2320**;
  `hist = tail_checkpoint(history_end=2335)` = (2335−16)/16·16 = **2304**; `hist_cut`
  (request-checkpoint loop, `scheduler.cpp:1809`) cuts the first chunk at **2304** before
  `wtail`'s own cut can happen; the next chunk ends at the window tail **2320** (16), and
  17 tokens remain.

A `-vv` probe on the 102 snapshot (`~/m103/probe102.log`) shows exactly that:

```
T engine.cpp:2257  step 0: 2304 tok / 1 seq, 0 logit row(s) -> tokens 0
D scheduler.cpp:1193  request 1: a snapshot at 2320, where its chat history ends (2335)
T engine.cpp:2257  step 1: 16 tok / 1 seq, 0 logit row(s) -> tokens 0
T engine.cpp:2257  step 2: 17 tok / 1 seq, 1 logit row(s) -> tokens 15
```

Config-only attempts (`~/m103/probe_notail.log`): `prefill-tail-snapshot: off` gives
2320 + 17 (the `wtail` cut is for the linear state and does not consult the flag).
`prefix-resume: exact` skips the window tail, but changes resume-grid semantics (and
its probe OOM'd under a transient held-477 GiB window); not chosen. `max-tok`/`chunk
quantum`/`busy-prefill-chunk` do not enter a lone 2337-token prefill. The rule needed a
code change.

## Code diff (the whole change)

- `core/sched/scheduler.cpp` `Scheduler::tail_checkpoint`: split the window branch.
  `window_ckpt` (window only, snapshot taken inside the chunk) keeps
  `kWindowSnapshotMin`; `window_tail` (linear state, snapshot is the chunk's last
  token's so it costs a step) takes the tail only where nearest's linear rule takes one:
  `t > I && t - t/I*I >= max(Q, I/4)` (with the same `(target - max(Q,16))/Q*Q` window
  margin). Below the first interval both return −1, so a prompt inside one interval runs
  as one chunk. For 2337: `plan_chunk(0, 2337, 6144)` returns 2337, no checkpoint cut.
- `tests/sched_test.cpp`: `a_window_tail_snapshot_does_not_split_a_prompt_inside_the_first_interval`
  (linear + windowed fixture, I=2048: 1000-token prompt one chunk/no snapshot; 3000
  keeps the tail snapshot at 2880; 2200 takes none at 64 past the interval).

`-vv` on the new build (`~/m103/probe_new.log`): `step 0: 2337 tok / 1 seq, 1 logit
row(s) -> tokens 15` — one chunk. AR=2337 → MoE T=14022 slots (was 13824; scatter
scratch B=ceil(14022/512)=28 blocks, still covered by `r4d_rad_moe_scatter_scratch`),
well inside the 6144-token budget/arena; the paired row below confirmed the load at
held 149/elastic 336 GiB.

## Tail share before the change

- 102 warm profile (`~/m102/prof_warm_slice.log`, per-op dumps every step): doc prefill
  main chunk MoE (gate+down, 80 `moe_gemm_ggml` calls) **937.3 ms**; tail 16 = **98.2 ms**
  (80 calls); tail 17 ≈ **108 ms** (same 80-call tile in the dump that also carries the
  decode step, −19.9 ms) → tails ≈ **206 ms, 18 %** of doc-prefill MoE; tail 16's whole
  profile-table step delta is 236.1 ms vs main's 2642.1 ms.
- Fresh before profile this slice (`prof_before103.log`, held 375.23; see below):
  main **976.4 ms**, tail 16 **113.7 ms**, tail 17 ≈ **115 ms** → tails ≈ **229 ms,
  ~19 %** of doc-prefill MoE.
- Paired battery: removing both tails saved **352.99 ms** of the 2952.12 ms doc prefill
  (−11.96 %), i.e. ~12 % of wall, consistent with ~19 % of MoE plus the tail chunks'
  other ops.

## Paired quiet battery (`~/m103/warm/pair103.log`, `pair103w.sh`)

Warm held window restored with the 220 GiB `demote_touch.py` (`~/m93b/demote_touch.py`,
released in 9.5 s; 102-tip base `~/m102f/snap` = copy of 102 final `~/m102/snap`).
Command: `~/m98/bat98b.sh <tag> /Users/hlabs1/m103/warm` with `BIN=~/m102f/snap/radiance
CFG=~/m102f/snap/mac-daily.yaml` (base) and `~/m103f/snap/radiance` + `mac-daily.yaml`
(slice). All rows `qpre=0 qmid=0 qpost=0 maxq=0` (`:8020` killed, stop=0, no chaser).

| row | held / elastic GiB | doc prompt_n/prompt_ms | doc tok/s | doc predicted_n/ms | code predicted_ms |
|---|---:|---:|---:|---:|---:|
| base `b1` | 148.74 / 336.08 | 2337 / 2952.12 | 791.63 | 128 / 3402.06 | 2442.94 |
| slice `s1` | 149.33 / 335.49 | 2337 / **2599.13** | **899.14** | 128 / 3208.01 | 2442.02 |
| slice `s1b`* | 148.96 / 335.86 | 2337 / 2609.26 | 895.66 | 128 / 3159.13 | 2443.78 |

`s1` vs `b1`: doc prefill **−352.99 ms (−11.96 %)**, +107.5 tok/s (+13.6 %), no
regression (slice doc prefill ≥ paired base in the same held window; `predicted_ms` also
lower). *`s1b` finished with `qpost=1 max=1` (external TF request during the row) so it
is not counted as a quiet row; its contents equal `s1`.

### Six contents (deterministic; doc re-baselined)

Five contents unchanged across base/slice (= m90): `29x37` 4 /
`390e982518a50e280d8e2b535462ec1f`; `haiku` 87 / `b9744b105e723358c8b28c2b4e0405ca`;
`17x23` 28 / `78fde286d6e432c45c766b7b08d46512`; `hello` 26 /
`a771e39869e1d51f4502a605d202385f`; `code` 480 / `c2f6cbc45129cc5d1c841fc71514343d`.
`doc` **drifts** with one-chunk batching: base `394 / 45578d2c89643b3b4b1839d6aac4690a`
→ slice **`393 / 1ac81e4fc297371aca248a33f43b4906`**, identical on `s1` and `s1b`
(deterministic within the slice; re-baselined).

## kbench (`~/m103f/snap`, `~/m103/kb103.sh`, `kbench_final.log`)

Snapshot `~/m103f/snap`: `radiance` sha256
`2f19d6581fd29257d8cf39304034f1de99e75680a6e36b6961c7992e267cadac` (base
16f57bedb5ca...); `libr4d.so` MD5 `acca2ae5515295936c63140555a521f7` (unchanged from
102). Command: `rad-kbench --home radiance_home --kernels libr4d,libref --fixture <rkb>
--all-rows`, rec74 `--op index`.

- rows_ggml **22/22** (worst 1.824e-06); rec78 **40/40** (4.418e-05);
  rec91c_attn_m3 **56/56** (3.261e-09, 4 vacuous); rec91c_attn **144/144** (1.161e-04,
  4 vacuous); rec74 **29/30** (same pre-existing fail, 2.626e-03); rec74 `--op index`
  **10/10** (0.000e+00); rec93b_prefill **16/16** (7.390e-03); rec97_nax_i8 **4/4**
  (7.390e-03).

## Profile before/after (`prof103.sh`, `~/m103/prof_*.log`)

`profw.sh` protocol (hello max_tokens 4 then doc max_tokens 4, `profile-ops`, `:8020`)
run in TF-quiet windows (`qpre=0`, `done qpost=0`), base `~/m102f/snap` →
`prof_before103.log` (held 375.23 / elastic 109.59), slice `~/m103f/snap` →
`prof_after103.log` (held 367.86 / 116.96). These ran at held ~370 (weights-from-disk;
not the warm held-149 battery window), so absolute `prompt_ms` (16.64 s → 11.72 s) is
memory-state inflated; per-step `moe_gemm_ggml` deltas are the profile evidence:

- before, doc prefill 3 chunks: main chunk **976.4 ms** (80 calls), tail 16 **113.7 ms**
  (80 calls), tail 17 ≈ **115 ms** (80 calls; 160-call dump 156.9 ms minus the ~41.6 ms
  decode step) — tails ≈ **229 ms**.
- after, doc prefill 1 chunk: one 80-call step ≈ **976 ms** (dump +160 calls 1016.6 ms
  includes the ~40 ms decode; 5 dumps vs 8 — the two tail steps are gone).
- `-vv` probe (`probe_new.log`) confirms `step 0: 2337 tok / 1 seq`; `probe102.log`
  confirms the old `2304 + 16 + 17`.

## Gate

- Code commit `144e6f97`: first gate hit only the known ccache `__FILE__` failures
  (69 `text_test`, 84 `quant_test`, 86 `recipe_test`; 4 objects incl. `front_test`
  rebuilt with `CCACHE_DISABLE=1`, 177/177 pass, no repo change); rerun gate **PASS
  `90d0206cf6c23104`** (170.7 s, 3 steps, smoke-mac ok).
- Report/task/MEMORY commit `6fc3c5cc` final gate **`256f1371b73ebd60` PASS** (29.1 s,
  3 steps, smoke-mac ok) — digest cited in Result/report/MEMORY by the following
  citation commit (pattern as 102). No merge.

## Risks / limits

- `window_tail` models (linear state + trunk window) now take no tail snapshot for a
  prompt shorter than the first checkpoint interval (12288 here): the prompt runs whole
  and a next turn re-prefills instead of resuming at the 16–48-token tail snapshot. This
  is the deliberate trade for removing a full routed-MoE tile per tail chunk; prompts past
  the interval still take the tail snapshot where nearest's linear rule takes one (a
  quarter interval over the interval checkpoint). `window_ckpt` (window-only) unchanged.
- Doc text drifted once (394/45578d2c → 393/1ac81e4f) from the one-chunk MoE batch; five
  other contents are unchanged and the slice is deterministic. Byte-identical output was
  not preserved on the doc prompt.
- Profile before/after ran at held ~370, not the warm 149 window (TF re-pinned mapped
  pages after the battery; later demote touches no longer lowered `already held`), so
  absolute profile times are inflated; the matched held-149 paired battery is primary.
  Tail share is from profile step deltas, not a separate 2304-token prompt timing.
- No second fully quiet slice row: `s1b` ended with `qpost=1 max=1` (external TF
  request), though its content equals `s1`; `s1` is the quiet paired row.
- Stretch ≥850 met (899.14), ≥1000 missed.

## Files changed

- `core/sched/scheduler.cpp`
- `tests/sched_test.cpp`
- `docs/reports/103-prefill-onechunk.md`
- `tasks/103-prefill-onechunk.md`
- `MEMORY.md` (one slice line)
