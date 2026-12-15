# 42 — 1214 ngram-12 divergence and hybrid lookup correctness

**Branch:** `night/42-1214-ngram-verify` (base `night/41-1214-dspark-hybrid`)
**Status:** complete — verdict: **engine bug** in the TP4 MoE all-reduce handoff, triggered by
`max_seqs * (1 + n_spec)` covering the prompt's prefill row count `T` while `T > kArPcnMaxRows`.
The 48-row GPU kernel band is not the cause; the hybrid lookup half is byte-exact.

## Verdict

**Engine bug: missing TP all-reduce on prompt prefill when `32 < T <= max_seqs*(1+n_spec)`.**

At TP4 the MoE block's `ar_out_take = kArOutExact` predicate skips its own all-reduce for every
step with `T <= ar_wide_write_rows(g)`, where `ar_wide_write_rows = max_seqs * (1 + n_spec)`
(`arch/common/rad_linear.h:309-333`, `arch/common/rad_block_moe_q.h:770-772`). The fused consumer
that is supposed to absorb that sum, `ar_mhc_post_collapse_rmsnorm` (`ar_pcn_a`), is only issued
when `T <= kArPcnMaxRows = 32` (`arch/deepseek41/deepseek41.cpp:868, 890, 3170, 3619`).
`moe.ar_out_rows` is set to `kArPcnMaxRows` for non-TP4 worlds only
(`arch/deepseek41/deepseek41.cpp:2441`), so at TP4 nothing caps the skip predicate at 32.

Result: for a prompt whose prefill row count `T` is in `(32, max_seqs*(1+n_spec)]`, every layer's
MoE output is left **unreduced** across the four ranks. The prompt state is wrong before the first
sampled token, which is why the divergence starts at character 0 on all three prompts.

This explains the measured truth table exactly without invoking the 48-row kernels:

| arm | `max_seqs*(1+n_spec)` | prompt tokens `T` | `32 < T <= bound`? | output vs spec-off |
|---|---:|---:|---|---|
| spec-off | 4 | 47 / 40 / 40 | no | reference |
| ngram-12 seq4 | 52 | 47 / 40 / 40 | **yes** | differs, `6e7474cb…` etc. |
| ngram-11 seq4 | 48 | 47 / 40 / 40 | **yes** | identical to ngram-12 (differs from off) |
| ngram-12 seq3 | 39 | 47 / 40 / 40 | no (`39 < 40`) | byte-identical to off |
| hybrid seq4 spec5 | 24 | 47 / 40 / 40 | no | byte-identical to off |

The old daily's `spec-ngram: 12` with `max-num-seqs: 4` did not diverge because of crossing a
48-row exact kernel band (`4*13=52 > 48`): `spec-ngram: 11` at exactly 48 rows is still broken,
and lowering to 3 sequences works because `3*13=39` is below the 40/47-token prompts, not because
39 is below 48. The named 48-row cutoffs (`kWmRows`, `kGgDecodeRows`, `kMdMaxT=288`) use the
narrowed operand row count (prefill 47/40, verify <=13), so those kernels stay in their scalar
band in every arm and are not implicated. The `sampler: ... N rows` startup line (4/39/48/52/24)
is another consequence of the same `max_seqs*(1+n_spec)` product, not a kernel-band selector.

Smallest next fix (not applied in this slice; no engine code changed): make the MoE handoff-skip
predicate and the fused `ar_pcn_a` issue predicate use the same cap, `kArPcnMaxRows = 32`, at TP4
— e.g. set `moe.ar_out_rows = kArPcnMaxRows` for all worlds at
`arch/deepseek41/deepseek41.cpp:2441` and have `MoeQ::issues_ar` skip only when
`ar_out_rows > 0 && T <= ar_out_rows`, issuing `op_ar` otherwise instead of consulting
`ar_taken(kArOutExact)` for this handoff. (Equivalently cap the `kArOutExact` predicate for this
handoff to `min(ar_wide_write_rows(g), kArPcnMaxRows)`; do not globally narrow
`ar_wide_write_exact` because other consumers use the wider bound.)

## Method and arm configs

- Frozen binary/home: `ds41-1214-uncensored-toolfix-20261215` (`radiance` sha256
  `417de3eac9c98d31947c11d777384c6a69abf163789fa76f8f315e4019be8ca8`, source `3e7add5b`;
  `arch/common/rad_linear.h`, `arch/common/rad_block_moe_q.h`, `arch/deepseek41/deepseek41.cpp`,
  `libr4d/r4d_ds41_{sparse,ggml}.hip` are unchanged between `3e7add5b` and this worktree).
- Container: `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`.
- Each arm booted alone on spare `:8011` via `ab-arm-boot.sh` with its own fresh `HOME`
  (`s42/home-<arm>`), watchdog stopped and `:8010` stopped for the window, caches dropped
  between arms. Daily restored at 13:08:15 and verified below.
- Common config: TP4 exact, max-model-len 409600, max-num-batched-tokens 6144,
  busy-prefill-chunk 1024, kv-cache-dtype fp8, placement expert_tiered,
  weights-disk-tier true, ngram-placement disk, prefix-resume nearest,
  chat-template-kwargs `{"enable_thinking": false}`, prefill-room-gate off,
  checkpoint-interval 8192, expert-profile/pin-top as daily.

Arm keys (all `port: 8011`, `host: 127.0.0.1`; off/ngram pool 64000, hybrid pool 72000):

| arm | max-num-seqs | num-speculative-tokens | spec-ngram | other keys | startup sampler rows |
|---|---:|---:|---:|---|---:|
| off | 4 | 0 | 0 | — | 4 |
| n12s4 | 4 | 12 | 12 | — | 52 |
| n11s4 | 4 | 11 | 11 | — | 48 |
| n12s3 | 3 | 12 | 12 | — | 39 |
| hybrid | 4 | 5 | 0 | `draft-hybrid: on`, `draft-expert-placement: host` | 24 |

Startup lines captured from each arm log:

```text
off    : I[0] sampler: 129280-token vocabulary (32320 this rank), 4 rows, 1010 mask words (3.95 KiB per row)
         (no drafter / speculation line)
n12s4  : I[0] sampler: 129280-token vocabulary (32320 this rank), 52 rows, 1010 mask words (3.95 KiB per row)
         I speculation: prompt lookup only (--spec-ngram 12) -- the container's draft head is left out: not declared, loaded or placed
n11s4  : I[3] sampler: 129280-token vocabulary (32320 this rank), 48 rows, 1010 mask words (3.95 KiB per row)
         I speculation: prompt lookup only (--spec-ngram 11) -- the container's draft head is left out: not declared, loaded or placed
n12s3  : I[1] sampler: 129280-token vocabulary (32320 this rank), 39 rows, 1010 mask words (3.95 KiB per row)
         I speculation: prompt lookup only (--spec-ngram 12) -- the container's draft head is left out: not declared, loaded or placed
hybrid : I[0] sampler: 129280-token vocabulary (32320 this rank), 24 rows, 1010 mask words (3.95 KiB per row)
         I speculation: 'dspark' proposes 5 token(s) in ONE block pass over 5 row(s) (mask id 128799, window 129); prompt lookup fills in for any sequence it declines
         I --draft-hybrid on: a sequence whose prompt lookup matches 8 or more tokens back verifies the lookup's proposal instead of the head's, and its next step is planned after the commit
```

All arms logged `I chat: template loaded (17134 bytes); tools=1 tool_calls=1 system=1 thinking=1 [1214 contract]`.

Commands per arm (`S=~/.hermes/profiles/harbor-abl/cache/scratch/s42`):

```text
bash $S/boot-arm.sh <tag> $S/arm-<tag>.yaml
python3 $S/correctness42.py 8011 $S/<arm> 42-<arm> code    # off and hybrid used mode "both"
bash $S/stop-arm.sh <tag>
```

## Correctness: 3 x 1024-token greedy code prompts

Prompts are the s41 `correctness.py` set (Rust LRU, Python token-bucket limiter, BOM SQL recursive
CTE), temperature 0, max_tokens 1024, natural stop, fresh boot per arm. Full text saved under
`s42/<arm>/42-<arm>-code{0,1,2}.txt`.

| prompt | spec-off | n12s4 | n11s4 | n12s3 | hybrid |
|---|---|---|---|---|---|
| 0 Rust LRU | `a71007292660f2b1…` (3442) | `6e7474cbb0f3d312…` (3891) | `6e7474cbb0f3d312…` (3891) | `a71007292660f2b1…` (3442) | `a71007292660f2b1…` (3442) |
| 1 token bucket | `f9d95ac15b2c89d3…` (4078) | `34fc5b6e95b8e33f…` (4004) | `34fc5b6e95b8e33f…` (4004) | `f9d95ac15b2c89d3…` (4078) | `f9d95ac15b2c89d3…` (4078) |
| 2 BOM SQL | `e08d072397e72c49…` (3412) | `da9f2eab76347283…` (4203) | `da9f2eab76347283…` (4203) | `e08d072397e72c49…` (3412) | `e08d072397e72c49…` (3412) |

Full sha256 values:

```text
off   code0 a71007292660f2b169d21c5a99acf4e3ac18a2c1cbb3c3231d2da0bcd5639870  3442 chars
      code1 f9d95ac15b2c89d318d01d261caee4aaf8956458e4b7b93d092251dc372a3dce  4078 chars
      code2 e08d072397e72c49f3e3a63ee78886a0686859e03a6c13e27b977d6a381b9a4d  3412 chars
n12s4 code0 6e7474cbb0f3d31254353c77ef4054aca9732692f0804278784f0bc6ef76c659  3891 chars
      code1 34fc5b6e95b8e33f6e2c8d495eb617709a73d0c71444b8fcaff809fc554359ff  4004 chars
      code2 da9f2eab7634728389ced9f0de3bd1f37276e9cd582567e5cd14807b14d9c0ba  4203 chars
n11s4 code0/1/2: byte-identical to n12s4
n12s3 code0/1/2: byte-identical to off
hybrid code0/1/2: byte-identical to off
```

First difference for every failing prompt (off vs n12s4 and off vs n11s4): **character index 0,
line 1** — the very first generated token differs; this is a prompt-state corruption, not a late
sampling flip or fence/format change. Examples of line 1:

```text
prompt 0 off   : ```rust
         ngram : to a complete Rust implementation with a small test module and docs comments on every public item. Let me think through the design carefully.
prompt 1 off   : ```python
         ngram : (Python) and (CLI) are not specified in the prompt, but the user asks for a Python token bucket rate limiter with a monotonic clock, a burst parameter, and a CLI demo. I need to provide code. Let me think carefully.
prompt 2 off   : # Bill of Materials (BOM) Schema + Recursive CTE
         ngram : a bill of materials (BOM) for a machine with sub-assemblies, with comments. Let me structure this as a recursive CTE problem.
```

### Sequence control (4 vs 3)

`max-num-seqs: 3` with `spec-ngram: 12` (39 rows) restores byte-identical output to spec-off on all
three prompts (hashes `a710…`, `f9d9…`, `e08d…`), with lookup speculation still active
(624/162, 96/25, 144/14 draft tokens/accepted). This is consistent with the `T` threshold above
(`T = 40/47 > 39`) and inconsistent with a 48-row kernel-band explanation (48 rows is within the
48-row cutoff yet still diverged; 39 rows is also within it and matched only because it is below
`T`).

### Per-request tokens and acceptance counters

All requests `temperature: 0`, `finish_reason: length`, `completion_tokens: 1024` for code prompts
and 160 for the repeat prompt. `/metrics` deltas captured around each request
(`s42/<arm>/metrics-*.txt`, `s42/<arm>/42-<arm>.json`):

| arm | prompt | prompt_tok | draft accepted / proposed | lookup proposals (held, held hits) | decode steps / unspec rows |
|---|---|---:|---:|---|---|
| off | 0 / 1 / 2 | 47 / 40 / 40 | 0 / 0 | 0 / 0 / 0 | 1023 / 1023 each |
| n12s4 | 0 | 47 | 18 / 96 | 240 (232, 86) | 1005 / 997 |
| n12s4 | 1 | 40 | 44 / 240 | 307 (287, 123) | 979 / 959 |
| n12s4 | 2 | 40 | 109 / 492 | 342 (301, 182) | 914 / 873 |
| n11s4 | 0 | 47 | 29 / 143 | 229 (216, 75) | 994 / 981 |
| n11s4 | 1 | 40 | 47 / 242 | 304 (282, 118) | 976 / 954 |
| n11s4 | 2 | 40 | 118 / 528 | 333 (285, 167) | 905 / 857 |
| n12s3 | 0 | 47 | 162 / 624 | 343 (291, 218) | 864 / 812 |
| n12s3 | 1 | 40 | 25 / 96 | 349 (341, 179) | 998 / 990 |
| n12s3 | 2 | 40 | 14 / 144 | 414 (402, 219) | 1009 / 997 |

The lookup/verify machinery itself is working (proposals, held-back accounting, accepted drafts);
the target output diverges because the prefill activation was already wrong before drafting began.

## Hybrid lookup half

The promoted daily config (`num-speculative-tokens: 5`, `spec-ngram: 0`, `draft-hybrid: on`) was
run on the same freeze/container. `hybrid_lookup`/`hybrid_head` are the `/metrics` deltas of
`radiance:draft_hybrid_lookup_total` and `radiance:draft_hybrid_head_total` per request.

| request | sha256 vs spec-off | chars | prompt/completion tok | hybrid_lookup | hybrid_head | draft accepted / proposed | wall |
|---|---|---:|---:|---:|---:|---:|---:|
| code0 | **identical** (`a7100729…`) | 3442 | 47 / 1024 | 10 | 8 | 799 / 1130 | 8.12 s |
| code1 | **identical** (`f9d95ac1…`) | 4078 | 40 / 1024 | 2 | 2 | 800 / 1120 | 7.83 s |
| code2 | **identical** (`e08d0723…`) | 3412 | 40 / 1024 | 0 | 4 | 727 / 1480 | 10.29 s |
| repeat | **identical** to spec-off repeat | 316 | 209 / 160 | **24** | **0** | 135 / 135 | 1.23 s |

Verbatim-repeat prompt (24 `let vN = N*7;` lines, same `[s41speed-repeat-r0]` prompt as slice 41,
max_tokens 160): spec-off and hybrid both produce 316 chars with sha256
`a52df70603ee78666d02a45cae0b667dab2660e154dcef7cf19c9eebf523665f`; the hybrid's metrics show
`draft_hybrid_lookup_total = 24`, `draft_hybrid_head_total = 0`, i.e. every repeat step was served
by prompt lookup and still verified byte-exactly. The three code prompts were served by a mix of
head and lookup proposals (lookup/head deltas above) and are also byte-identical to spec-off. So
the hybrid's lookup half is lossless on this freeze.

## Daily restore and acceptance checks

After the last arm, `restore-radiance` restored `CURRENT`:

```text
restoring CURRENT=/home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-dspark-20261215
READY 13:08:15 radiance-daily-ds41-tp4 :8010 in 26s | models: DeepSeek-V4.1-Flash
answer check: {"q1": {"content": "OK", ...}, "q2": {"content": "391", ...}, "pass": true}
RESTORE_RC=0 timer=active enabled=enabled
health={"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
models: [('DeepSeek-V4.1-Flash', 'resident', '/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad')]
pid=489308 exe=.../ds41-1214-uncensored-dspark-20261215/radiance
```

`CURRENT` is unchanged (`ds41-1214-uncensored-dspark-20261215`), `:8010` is healthy and answers
(`391`, finish `stop`), and `serve-watchdog.timer` is active and enabled. The daily hybrid config
has bound `4*(1+5)=24 < 32`, so it cannot enter the failing `32 < T <= bound` interval; no live
change is needed from this slice.

## Artifacts

Scratch `~/.hermes/profiles/harbor-abl/cache/scratch/s42/`: `arm-{off,n12s4,n11s4,n12s3,hybrid}.yaml`,
`correctness42.py`, `compare.py`, `boot-arm.sh`, `stop-arm.sh`, `window-down.sh`,
`restore-daily.sh`, `arm-<tag>.log`, `boot-<tag>.out`, `correctness-<tag>.out`,
`<arm>/42-<arm>.json`, `<arm>/42-<arm>-*.txt`, `<arm>/42-<arm>-*.response.json`,
`<arm>/metrics-*.txt`, `compare-off-*.json`.
