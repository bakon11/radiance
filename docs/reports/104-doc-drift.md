# 104 — doc-row drift after the v2.13.0 sync + clean paired battery

**Result:** no code change — the doc row's drift is **not** from the v2.13.0 sync: the pre-sync 103
build (`~/m103f`) drifts the same way in one boot (420/`9a6bf44d`, 393/`1ac81e4f`, 393,
404/`ef87bf50`, 393). It is the **spec-on** decode path: with `num-speculative-tokens: 0` the doc row
is deterministic **393/`1ac81e4f`** (8/8 repeats in one boot; another spec-0 boot's warm rows 393×3);
with speculation on (the standard battery, `num-speculative-tokens: 5`) identical requests inside one
boot give different texts (mup13f: 420, 393, 393, 391/`1291b119`). Mechanism: the doc continuation
hits a **near-tie at token 33** (` shrink` −0.9582 vs ` cut` −1.0202 vs ` compress` −1.4485), the
spec-on first-token logprob already differs from spec-off's (−0.03830452 vs −0.03833229) and the
draft chain varies per step (`draft_n`/accepted 195/88, 205/89, 205/86, 210/85, 210/88 for the same
128 tokens), so the argmax at 33 flips and the rest of the text follows. Lookup-only speculation
(`spec-ngram: 5`, DSpark head not loaded) drifts too → not the DSpark drafter. `393/1ac81e4f` is the
**modal hot result** under the standard battery (and both rows of the paired battery), not a
deterministic one. Paired quiet battery (TF `:8000` stopped for both rows, held **166.37 / 166.39
GiB**): doc prefill base `b3` **2337/2595.3 ms = 900.5 tok/s** vs slice `s3` **2337/2607.6 ms =
896.2 tok/s** (+12.3 ms, +0.47 %, inside 103's own `s1`/`s1b` 10 ms spread) → **no regression**; both
rows doc **393/`1ac81e4f`**, five non-doc contents = m90. Gate on the report commit `3d372924`: **`c393ae7c8f52169b` PASS** (193.9 s, 3 steps: build-host,
build-mac, smoke-mac `radiance-on-mac-ok`; the first host step hit only the known ccache `__FILE__`
tests `text_test`/`quant_test`/`recipe_test`, 3 objects rebuilt `CCACHE_DISABLE=1`, 177/177 pass, no
repo change).

## Reproduce — same binary, same config, same request, one boot

`~/m104/docrep.sh TAG N 128 [SPEC]` (mup13f = sync tip build, mup13f config; one server per tag,
N identical doc requests in order). `~/m104/*.json`:

| tag (build) | config | doc rows in one boot, in order (chars/hash8 (draft_n/accepted)) |
|---|---|---|
| `u13_spec5` (mup13f) | spec 5 | 420/`9a6bf44d`(210/88), 393/`1ac81e4f`(210/85), 393/`1ac81e4f`(210/85), 391/`1291b119`(210/88) |
| `u13_spec0` (mup13f) | spec 0 | 485/`da08e271`, 393/`1ac81e4f`, 393, 393 |
| `u13_spec0b` (mup13f) | spec 0 | 393/`1ac81e4f` ×8 (all eight incl. the first request) |
| `u13_ngram5` (mup13f) | `spec-ngram: 5` | 445/`fbc6c1a6`(145/38), 393/`1ac81e4f`(140/39) ×4, 394/`45578d2c`(140/39) |
| `m103_spec5` (m103f) | spec 5 | 420/`9a6bf44d`(205/89), 393/`1ac81e4f`(195/88) ×2, 404/`ef87bf50`(205/89), 393 |
| `lp128` (mup13f) | spec 5 + logprobs | 420/`9a6bf44d`(205/89), 393/`1ac81e4f`(210/85) ×4 |
| paired `b3`/`s3` | spec 5 | 393/`1ac81e4f` both (draft 195/88 and 205/86) |

So: spec off → 393/`1ac81e4f` in 11 of 12 requests over two boots (the twelfth is `u13_spec0`'s
cold first request, 485); spec on → the same boot returns different doc texts. Pre-103 rows (saved
JSONs, `~/m100`–`~/m102`) were 394/`45578d2c` every
time; only after 103's one-chunk prefill did the text move to the 393 branch that carries the tie
(103's own rows: `m103/b1` 393, `m103/s1` 394, `m103/s1b` 486/`e855d85e` — already mixed).

## Where the numbers move

- `lp13` (spec 5, 30 tokens, logprobs): all three rows same text (`87bd598c`, 70 chars) but the
  first-token logprob differs cold vs hot: −0.02011706 vs −0.03830452 (`-`; `Here` −5.0308 vs
  −4.7009). `lp0` (spec 0): hot −0.03833229 → **spec-on and spec-off prefill logits already differ**
  (2.8e-5 nats) at the same token.
- Near-tie at token 33 (`lp128`, logprobs/top-5): ` shrink` −0.9582, ` cut` −1.0202, ` compress`
  −1.4485 — 0.06 nats between the first two. The 1ac81e4f prefix runs to char 76
  (``…`i4r`) to ``), the first differing token is ` shrink`; the other variants take ` cut`
  (`9a6bf44d`, `45578d2c`, `1291b119`) or ` compress` (`da08e271`). Later alternatives sit on more
  near-ties of the same text: char 165 / 174 (`For large MoE…`, 445 and 404) and 238 (`capped` vs
  `bounded`, `45578d2c`).
- Cold first request (weights streamed from disk: doc prefill 9–25 s vs 3.3 s hot) has yet another
  logit set (`lp0` cold −0.0201) and usually another text — the source of the earlier 421/484/486/485
  outliers; it is not guaranteed (`u13_spec0b` i=0, 393).
- Not the DSpark drafter: `u13_ngram5` (prompt lookup only) slipped once (394) among 5 hot repeats.
- Not the sync: `m103f` (pre-sync, 4a199c00) gives 420/393/393/404/393 in one boot; both builds
  produce the same texts (420 `9a6bf44d`, 394 `45578d2c`, 393 `1ac81e4f`).

So `393/1ac81e4f` is NOT deterministic under the standard battery (spec 5): it is the modal hot
result. It IS the deterministic result with `num-speculative-tokens: 0` (8/8), which is exactly the
103 baseline hash. No code fix: this is the spec-on verify path differing at the 1e-5..1e-2 nat level
from plain decode, amplified by a near-tie, not a regression of any one op (and not a bug this slice
can pin to a row; `--num-speculative-tokens 1` is refused — the DSpark head proposes a block of 5).

## Paired quiet battery (the accepted pair)

TF `:8000` had been saturated for hours (requests_running 4 / waiting 2). Per Bakon: TF was stopped
for the whole pair and restored after. `kill -9 77005` → launchd restarts in ~6 s (pid 77543,
`local.tensorfold`, KeepAlive); `kill -STOP 77543` the moment the new pid appeared (before it wires
its 282 GiB: wired 306 → 11 GiB), two 220 GiB `demote_touch.py` passes → serve `already held` **166.37
/ 166.39 GiB** (elastic 318.45 / 318.46). Both rows with TF frozen (`tf_state 000`; `~/m104/bat104.sh`
counts an unreachable metrics endpoint as 0 — `qpre=qmid=qpost=maxq=0`, `:8020` killed, samples 3/4),
then `kill -CONT 77543` and TF verified up (`/v1/models` 401 = key required, metrics 0/0).

`~/m104/warm/pair104.log`, `pair104b.sh`; rows `b3` (m103f = 4a199c00 build, sha256 `2f19d658…`) and
`s3` (mup13f = sync tip 8a90f573):

| row | held / elastic GiB | doc prompt_n/prompt_ms | doc tok/s | doc predicted_n/ms | code predicted_ms |
|---|---:|---:|---:|---:|---:|
| base `b3` | 166.37 / 318.45 | 2337 / 2595.3 | 900.5 | 128 / 3163.2 (40.5 t/s) | 2443.2 |
| slice `s3` | 166.39 / 318.46 | 2337 / **2607.6** | **896.2** | 128 / 3299.7 (38.8 t/s) | 2408.1 |

Delta: doc prefill **+12.3 ms (+0.47 %)** — inside 103's `s1`/`s1b` spread (2599.13 / 2609.26) →
**no regression**; code predicted −35.1 ms (−1.43 %); doc predicted +136.5 ms is spec-accept noise
(draft 195/88 vs 205/86). Contents: **both rows identical**, doc **393/`1ac81e4f`**, five non-doc =
m90 (`29x37` 4/`390e9825`, `haiku` 87/`b9744b10`, `17x23` 28/`78fde286`, `hello` 26/`a771e398`,
`code` 480/`c2f6cbc4`). 103 reference at held ~149: base 2952.12 / slice 2599.13.

### First attempt (superseded, not the pair)

`b1`/`s1` (TF up and idle, `qpre=qmid=qpost=maxq=0`, 46/59 zero samples live) at held 316.49 / 320.11
GiB — a 3.6 GiB window gap and cold-start noise (`29x37` 2043.5 vs 4510.8 ms; doc 4080.6 vs 6057.7
ms) → not used for the verdict. Contents doc 393/`1ac81e4f` both rows.

## kbench

No code changed (docs only) → kbench not re-run; 103 / sync floors stand (`~/mup13f` gate
`5f58e12089cdf944`).

## Risks / limits / open items

- The drift is characterised at the logit level, not pinned to a named Metal row: the spec-on verify
  step (6-row batch) is not bit-identical to the plain decode, and the observed logprob deltas are
  ~1e-5 nats (spec on vs off at token 0) up to ~2e-2 (cold prefill). A batch-invariance fix across
  the verify band would be the general cure; not attempted here.
- `--num-speculative-tokens 1` is refused by the DSpark head (block 5), so the verify height could
  not be bracketed directly; `spec-ngram: 5` was the drafter-free arm.
- Pre-103 the doc text (394/`45578d2c`) was stable in every recorded row; the 103 one-chunk prefill
  moved it onto the 393 branch that carries the token-33 tie. So the drift is a 103-era sensitivity,
  not a v2.13.0 sync regression.
- TF was frozen (SIGSTOP) for the pair, so `qpre/qmid/qpost/maxq=0` is by absence of the metrics
  endpoint, not a live 0 read (the superseded pair `b1`/`s1` is the live-zero evidence). TF was
  restored and verified up afterwards. `:8020` killed after every batch; AMD `:8010` untouched.
- Artifacts on the Mac: `~/m104/{u13_spec5,u13_spec0,u13_spec0b,u13_ngram5,m103_spec5,lp13,lp128,lp0}.json`,
  `~/m104/warm/{b1,s1,b2,b3,s3}.{json,quiet.json,tfmon,log}`, `serve104_*`, `pair104.log`.

## Files changed

- `docs/reports/104-doc-drift.md`
- `tasks/104-doc-drift.md`
- `MEMORY.md` (one slice line)
