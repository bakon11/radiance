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
