# 41 — DSpark + lookup hybrid on the 1214 daily candidate

**Branch:** `night/41-1214-dspark-hybrid` (base `night/40-1214-rolling-contract`)
**Status:** in progress — gating the 1214 DSpark + prompt-lookup hybrid against the same-day
ngram-12 daily control and a spec-off arm on spare `:8011`; promotion verdict follows the
measurements and the daily is restored before this slice ends.

## Kickoff brief

Task as understood: the uncensored 1214 daily currently runs prompt lookup only
(`spec-ngram: 12`, which forces the container's DSpark head off). The 1214 container carries
a native 5-token DSpark block drafter (3 stages, 128 experts top-3, target layers 37-39,
noise token 128799, Markov rank 256, ~7.92 GiB MXFP4), and the toolfix freeze binary
(`417de3ea…`, source `3e7add5b` + `6587ef94` DSpark MXFP4 declare) already declares and
serves it. Quick spare evidence showed high acceptance and roughly double the spec-off decode
speed. This slice gates it properly before any promotion.

Plan:

1. Add a persistent arm YAML `ds41/this-machine/tp4-dspark-1214.yaml` — the daily container
   with `spec-ngram: 0`, `num-speculative-tokens: 5`, `draft-hybrid: on`,
   `draft-expert-placement: host`, `host-pool-mib: 72000`, `prefill-room-gate: off`, same
   TP4 exact / 409600 context / fp8 KV / daily model flags.
2. Run three spare `:8011` arms against the same frozen toolfix binary/home and uncensored
   1214 container, each with its own HOME and same prompt set: DSpark-hybrid, the daily's
   current ngram-12 config (control), and spec-off.
3. Correctness/lossless: greedy/0, 1024-token code generations on the 3 prompt-hash prompts
   vs both controls; record sha256 and first diff; treat any real logic corruption as a
   failure, and use the HE/GSM gate to judge formatting/row-count differences.
4. Quality: HE@164 and GSM@200 on the DSpark-hybrid candidate vs the same-day ngram-12
   control (no regression beyond ±2 tasks; daily is 156/164, 196/200), plus multi-turn tool
   replay 3/3 and a vision smoke.
5. Speed: same fresh-code, fresh-prose and repeat prompts on both arms at the daily flags;
   record acceptance per draft position from `/metrics`, decode tok/s, and a BetterBench
   `--quick` if the arms run long. DSpark must beat or tie ngram-12.
6. Memory safety on the candidate: host soak, mempress, long4096, and the host RAM ledger
   (72 GiB host pool on the 125 GiB box); fail on mempress/MES or host OOM.
7. Promote only if all gates pass and speed wins or ties with no quality regression: create
   freeze `ds41-1214-uncensored-dspark-20261215`, copy the daily freeze with the DSpark YAML,
   append MANIFEST evidence and rollback, run `harbor promote`, repoint `CURRENT`, restore
   `:8010` with the watchdog active, and run the full daily checks. Otherwise leave
   `ds41-1214-uncensored-toolfix-20261215` in place and record the exact failing gate.

Acceptance: this report contains the arm YAML, per-arm commands, lossless hashes/diffs,
HE/GSM, speed and acceptance-per-position, mempress/soak/long4096, and the promote/no-promote
verdict; `:8010` is healthy and answering, the watchdog is active, and `CURRENT` is recorded
explicitly (changed only if the candidate passed and won or tied).
