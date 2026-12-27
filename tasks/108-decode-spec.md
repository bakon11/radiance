# 108 — decode spec/depth A-B (config-only lever C)

**Status:** ready
**Size:** S–M · **Base:** `mac/metal` @ `317f6c97` · **Branch:** `night/108-decode-spec`
**Mac flag:** host-only until `/home/don/.hermes/cache/scratch/mac_free_106` exists; no ssh before it.

## What

Decode lever #3 from `docs/plans/decode-parity.md` (slice C): **no kernel code**. Today's Mac
daily config (`deploy/mac/mac-daily.yaml`): `num-speculative-tokens: 5`, `spec-ngram: 0`,
`draft-hybrid: on`; the core has same-step adaptive depth (`core/sched/draft_depth.h`,
`--draft-depth adaptive`, `--draft-depth-load`) **not set** on the Mac daily.

Fresh research (107, `docs/research/decode-research-107.md`): A/B `spec-ngram 16` with fixed
depth (OptiQ 1.62× coding turns, adaptive depth −4–17 %); haiku acceptance 6/80 is draft
quality; a spec-off fallback for low-acceptance rows may win there.

## Goal

1. A/B on the six-row battery (same serve, same window; per-row `predicted_per_second`,
   `draft_n`/`accepted`, content hashes):
   - baseline (current config),
   - `spec-ngram: 16` (with fixed depth),
   - `--draft-depth adaptive` (and `--draft-depth-load` as documented),
   - optionally `num-speculative-tokens: 0` for a row whose acceptance is poor (haiku),
   - combine the winners.
2. If a config wins on the battery (doc row not worse, code/haiku better), commit it in
   `deploy/mac/mac-daily.yaml` (plus any doc line) with the A/B table.
3. If existing knobs are a no-op or worse, say so with the table — no config change.

## Acceptance

- A/B table in `docs/reports/108-decode-spec.md` (per row: tok/s, draft/accepted, hash);
  the winner committed or explicitly "no change"; gate PASS if code/config touched (config
  test `tests/config_test.cpp` may pin the deployed options — check); report + Result +
  `MEMORY.md` line; push fork `night/108-decode-spec`; no merge.

## Constraints

- TF `:8000` may be stopped for rows (traffic reroutes to `:8010`; restore after — handle in
  `docs/reports/104-doc-drift.md`), `:8020` only, killed after each batch; AMD `:8010` untouched;
  same window for compared rows; `qpre=qmid=qpost=maxq=0`.
- Build `scripts/mac/mac-build.sh`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`;
  gate with ccache as 103.

## Result

**Done (no merge; fork `night/108-decode-spec`).** No config change: `deploy/mac/mac-daily.yaml`
keeps `num-speculative-tokens: 5`, `spec-ngram: 0`, `draft-hybrid: on`. Six-row quiet battery
(TF `:8000` frozen `SIGSTOP` pid 91151 for all rows, two 220 GiB demote touches, held
151.72–155.10 GiB, qpre=qmid=qpost=maxq=0, `:8020` killed per row, TF restored `kill -CONT`
verified 401 + requests_running 0 waiting 0; binary `mup13f` sha256 `0a108b14…` = base code):
baseline 28.1 / 18.9 / 47.2 / 23.3 / 51.8 / 38.1 tok/s (repeat base2 28.0 / 19.5 / 47.9 / 23.7 /
53.0 / 38.9; hashes m90 `390e9825`/`b9744b10`/`78fde286`/`a771e398`/`c2f6cbc4`/`1ac81e4f`).
`spec-ngram: 16` (with `num-speculative-tokens: 16`, lookup-only — DSpark head not loaded) loses
code 21.5, doc 20.5, 17x23 23.3, 29x37 22.7; haiku 23.2; code/doc drift `093ad835`/`6aa2c7bc`.
`--draft-depth adaptive` + `--draft-depth-load on` is refused at startup on Metal
(`dsp_declare refused (-18)`, `rad_arch_declare returned unsupported`; spechub.so is host-only,
no device row for `dflash_couple_propose`) — needs a code slice. Spec-off (`num-spec 0`) wins
haiku 23.0 vs 18.9 but loses every other row (code 23.0, doc 20.9, 17x23 23.2, 29x37 23.2, hello
23.1). Extra `draft-min-accept: 1.8` test gates haiku after 2 verifies → 27.0 tok/s (15/4) but
also gates doc at ewma 1.25 → 21.4; not committable without a longer warm. Verdict: no change.
Report `docs/reports/108-decode-spec.md`; artifacts `~/m108` (Mac) and
`~/.hermes/cache/scratch/m108` (host). No code/config touched → kbench not re-run; gate on the
report commit `319355c1`: **`6cb2880a741ce2fa` PASS** (174.3 s, 3 steps, smoke
`radiance-on-mac-ok`; first attempt known ccache `__FILE__` tests, 4 objects incl. `front_test`
rebuilt `CCACHE_DISABLE=1`, no repo change; 201 fast + 196 unit pass, `declare_matrix_test`
skipped). No merge.
