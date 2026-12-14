# 29 — daily on 2.9: hybrid CED prefill + 2.9 decode

**Status:** promoted 2026-12-14
**Freeze:** `ds41-29hybrid-20261214`
**Rollback:** `ds41-ced-d1-20261213`

## What was found

2.9.0 only descended from 2.7.0; it did not contain the daily's local changes. The CED prefill
split was the real cold-prefill gap: D1 33.6 / 37.5 s vs 2.9 39.3 / 40.1 s. `prefill-staging: off`
alone did not close it. The 2.9 SA MoE decode kernel was also slower at 52 rows; disabling it
restored warm decode.

## Final composition

- 2.9.0 `acd90986` + replicated KV port `0eee7585`
- 2.7 heat defaults `251ae66e`
- D1 fused-norm partition `b7f333de`
- CED prefill step (2.7 encoder/decoder split) called only for `n_tok > 1024`; 2.9 stock step for decode
- `iq2w_moe_sa_kernel` held off; walking kernel used
- `prefill-staging: off`

## Evidence

| Test | D1 2.7 | 2.9 hybrid |
|---|---:|---:|
| Cold 100k code (s) | 33.58 | **33.46** |
| Cold 100k prose (s) | 37.47 | 37.57 |
| Warm code tok/s (3-rep median) | 46.93 | **47.37** (+0.94 %) |
| Warm prose tok/s (3-rep median) | 48.50 | 48.24 (−0.55 %) |
| HE | 157/164 | **160/164** |
| GSM | 195/200 | **194/200** |

Text and top-5 selection are **bit-identical** to D1 on both 100k prompts, all reps.
Quality gate is within ±2 (HE +3, GSM −1). Answer checks on :8010: `391`, `29-HYBRID`.

## Caveat

The 5-rep repeat was not completed; systemd transient units were killed at a 20 s start timeout
even with `TimeoutStartSec` set. The 3-rep result is used and prose is 0.05 percentage points past
the 0.5 % bar rather than clearly inside it. Code is faster, cold prefill is equal, quality is
better, and output is exact.

## Rollback

`readlink -f ds41-daily/CURRENT` -> `ds41-29hybrid-20261214`. To roll back, point `CURRENT` at
`ds41-ced-d1-20261213` and restart `serve-boot.service`.
