# 104 — doc-drift + clean paired battery after v2.13.0 sync

**Status:** ready
**Size:** M–L · **Base:** `mac/metal` @ `8a90f573` (v2.13.0 sync tip) · **Branch:** `night/104-doc-drift`

## What (the open fence from slice upstream-v2.13.0)

After the v2.13.0 sync the battery's `doc` row (2337-token prompt, max_tokens 128) is not reproducible:

| run | build | doc sha | chars |
|---|---|---|---|
| 103 baseline (`s1`, `s1b`) | m103f | `1ac81e4f` | 393 |
| sync slice `s7` | mup13f | `1ac81e4f` | 393 |
| sync base `b7` | m103f (same build as 103!) | `0dd55b68` | 421 |
| post-fix `quickbat` | mup13f | `eb7310` | 484 |
| pre-fix `s6` | mup13f pre-fix | `31d35078` | 104 (28 tok early stop) |

Five non-doc contents are byte-identical across all of them. So both base and slice vary run to run
on the doc row only. Root cause open. Op-graph facts from that slice: the merged trunk only changed
by the new `fill n=1 dtype=bf16 value=1` op (`shared_one` gate) and `gemm_nt_f32 … w_dtype=bf16`
(same provider `gemm_nt_f32_bf16`); the rest is DSpark fusions (`a_group=32` etc.).
`gemm_nt_f32` Metal fix (`e6cbc735`) is in `mac/metal` now.

Also from that slice: the paired quiet battery was **invalid** (rows ran at held ~321 GiB, TF
supervisor auto-restarted `:8000` 3 s after it was stopped) — so no paired prefill no-regression
row exists for the sync.

## Goal

1. **Reproduce** the doc variation: same binary, same config, doc row twice → does it vary?
   Then isolate the cause. First suspects, cheapest first:
   - `num-speculative-tokens: 5` (default battery) vs `0` — DSpark/spec path;
   - the new bf16 `fill value=1.0` (`shared_one`) / `gemm_nt_f32 w_dtype=bf16` paths;
   - draft acceptance / stop length (`finish: length` vs stop, 28-tok stop seen in s6).
   Compare hashes with spec off vs on; if spec on is the only varying path and spec off is
   deterministic, say exactly that.
2. If a fix is needed: root-cause it in the shared code (general, any model), commit; keep it
   small. If the drift is a legitimate upstream/concurrency property (e.g. spec decode float
   nondeterminism), record the evidence and say so — no code change just to paper over it.
3. **One clean paired quiet battery**: base = pre-sync `mac/metal` `4a199c00` (build or reuse
   m103f) vs sync tip, in the SAME memory window. TF `:8000` may be stopped briefly (Bakon:
   traffic reroutes) — if you stop it, keep it stopped for BOTH rows (the supervisor restarts it
   after ~3 s — check and account for that), or do both rows in the warm ~149 GiB held window.
   Report the held/elastic GiB for both rows. Verdict: doc/code prefill no regression (or a
   number).
4. Report `docs/reports/104-doc-drift.md` + Result + one `MEMORY.md` line; gate the final commit;
   push fork `night/104-doc-drift`.

## Acceptance (floors — all met → merge)

- Doc drift: either a root cause with evidence (and a fix if it is a real bug), or a clear
  evidence-backed statement of what varies and why, including whether the 103 baseline
  (`393/1ac81e4f`) is still the deterministic result under the standard battery.
- One valid paired quiet battery (qpre=qmid=qpost=maxq=0, `:8020` killed, same window both
  rows, GiB recorded): paired numbers + no-regression statement.
- kbench unchanged (floors as 103 only if code changed); gate PASS on the final commit; report
  + Result + MEMORY line.

## Stretch

- Whether the `fill bf16 value=1.0` op needs anything on Metal (a row exists? cost?).
- If a code fix landed: which of the six contents return to m90/103 hashes.

## Constraints & harness

- TF `:8000` live (may be stopped briefly, both rows same state); `:8020` only, killed right
  after each batch; AMD `:8010` untouched.
- Build `scripts/mac/mac-build.sh`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`;
  gate with ccache as in 103 (`CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1`, 4 `__FILE__` objects
  rebuilt with `CCACHE_DISABLE=1`).
- No merge. Push `fork night/104-doc-drift`.

## Result

**Done (no merge; fork `night/104-doc-drift`).** No code change: the doc-row drift is **not** the
v2.13.0 sync. The pre-sync 103 build (`~/m103f`) drifts the same way in one boot (420/`9a6bf44d`,
393/`1ac81e4f`, 393, 404/`ef87bf50`, 393) and both builds produce the same texts. With
`num-speculative-tokens: 0` the doc row is deterministic **393/`1ac81e4f`** (8/8 repeats in one boot,
393×3 warm in another); with speculation on (standard battery, 5) identical requests in one boot
differ (mup13f: 420, 393, 393, 391/`1291b119`). Cause: near-tie at token 33 (` shrink` −0.9582 vs
` cut` −1.0202 vs ` compress` −1.4485); spec-on first-token logprob −0.03830452 vs spec-off
−0.03833229; draft chain varies per step (195/88, 205/89, 205/86, 210/85, 210/88 for the same 128
tokens). Lookup-only spec (`spec-ngram: 5`, DSpark head not loaded) slips too (394 once) → not the
DSpark drafter. **`393/1ac81e4f` is the modal hot result under the standard battery, not
deterministic; it is the deterministic spec-0 result (= 103 baseline).** Paired quiet battery (TF
`:8000` frozen `kill -STOP` for both rows, restored and verified up after; `:8020` killed): base `b3`
(m103f = 4a199c00, sha256 `2f19d658…`) held 166.37/318.45 GiB doc **2337/2595.3 ms = 900.5 tok/s**,
predicted 128/3163.2; slice `s3` (mup13f) held 166.39/318.46 doc **2337/2607.6 = 896.2 tok/s**
(+12.3 ms, +0.47 %, inside 103's 10 ms `s1`/`s1b` spread), predicted 128/3299.7, code 2443.2→2408.1
(−1.4 %); both rows doc **393/`1ac81e4f`**, five non-doc contents = m90 → **no regression**. First
pair `b1`/`s1` (TF up, live zeros, held 316.49/320.11) superseded (window gap + cold noise 4080.6 vs
6057.7). No code change → kbench not re-run (103 floors stand). Report `docs/reports/104-doc-drift.md`;
report/task/MEMORY commit `3d372924`; gate **`c393ae7c8f52169b` PASS** on it (193.9 s, 3 steps, smoke `radiance-on-mac-ok`; first host step hit only the known ccache `__FILE__` tests, 3 objects rebuilt `CCACHE_DISABLE=1`, 177/177).
