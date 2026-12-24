# 108 — decode spec/depth A/B (config-only lever C)

**Result: no config change — `deploy/mac/mac-daily.yaml` stays at spec 5 / `spec-ngram: 0` /
`draft-hybrid: on`.** On the six-row quiet battery the baseline wins every row except `haiku`,
where spec-off wins (23.0 vs 18.9 tok/s); `spec-ngram: 16` is lookup-only (the DSpark head is not
loaded) and regresses code/doc; `--draft-depth adaptive` is refused at startup on Metal (no device
row for `dflash_couple_propose`); the existing `draft-min-accept` gate (extra check) turns haiku
into 27.0 tok/s but misfires on the doc row's first two verifies.

## A/B on the six-row battery

Same binary (`~/m103f`-class `mup13f/snap/radiance`, sha256 `0a108b14…` = base `317f6c97` code;
config-only slice, no rebuild), same window: TF `:8000` frozen with `SIGSTOP` (pid 91151) for
every row, two 220 GiB `demote_touch.py` passes first; held **151.72** (base) / **155.05**
(ngram16) / **155.09** (spec0, base2) / **155.10 GiB** (minacc), elastic 329.75–333.13;
`qpre=qmid=qpost=maxq=0` (TF metrics unreachable, counted 0; 3–5 samples per row); `:8020`
killed after every row; TF restored `kill -CONT` afterwards (verified `/v1/models` 401,
`requests_running 0 waiting 0`). AMD `:8010` untouched.

Cells: **tok/s · draft_n/accepted · md5[:8]** (`—` = no drafts proposed; predicted_n = 3/23/8/8/128/128
for 29x37/haiku/17x23/hello/code/doc). Baseline repeated as `base2` in the same window:
28.0 / 19.5 / 47.9 / 23.7 / 53.0 / 38.9 tok/s — run noise ±2–4 %; all baseline hashes identical
(m90: `390e9825`, `b9744b10`, `78fde286`, `a771e398`, `c2f6cbc4`, `1ac81e4f`).

| row | baseline | `spec-ngram: 16` (fixed) | `--draft-depth adaptive` | spec-off (`num-spec 0`) | `draft-min-accept: 1.8` |
|---|---|---|---|---|---|
| 29x37 | 28.1 · 5/1 · `390e9825` | 22.7 · — · `390e9825` | refused | 23.2 · — · `390e9825` | 28.0 · 5/1 · `390e9825` |
| haiku | 18.9 · 80/6 · `b9744b10` | 23.2 · — · `b9744b10` | refused | 23.0 · — · `b9744b10` | **27.0** · 15/4 · `b9744b10` |
| 17x23 | 47.2 · 10/6 · `78fde286` | 23.3 · — · `78fde286` | refused | 23.2 · — · `78fde286` | 47.9 · 10/6 · `78fde286` |
| hello | 23.3 · 20/6 · `a771e398` | 23.2 · — · `a771e398` | refused | 23.1 · — · `a771e398` | 23.7 · 20/6 · `a771e398` |
| code | 51.8 · 160/96 · `c2f6cbc4` | 21.5 · 48/5 · `093ad835` | refused | 23.0 · — · `c2f6cbc4` | 53.0 · 160/96 · `c2f6cbc4` |
| doc | 38.1 · 205/86 · `1ac81e4f` | 20.5 · 32/11 · `6aa2c7bc` | refused | 20.9 · — · `1ac81e4f` | 21.4 · 35/8 · `1ac81e4f` |

Doc predicted_ms: baseline 3334.3 (base2 3268.7), ngram16 6199.8, spec-off 6068.9, minacc 5929.8.
Haiku predicted_ms: baseline 1166.1 (base2 1130.7), ngram16 947.3, spec-off 957.0, minacc 813.5.

### Findings

- **`spec-ngram: 16` (with fixed depth): worse.** The parser refuses `spec-ngram: 16` beside
  `num-speculative-tokens: 5`, so the config sets both to 16; `spec-ngram` then serves
  prompt-lookup alone and the DSpark head is not loaded. It drafts poorly (code 48/5, doc 32/11)
  and pays a 17-row verify: code 51.8→21.5 tok/s, doc 38.1→20.5 (−58 %, −46 %). On haiku it
  matches spec-off (23.2 vs 23.0) because lookup proposes nothing. Code/doc contents drift
  (482/`093ad835`, 447/`6aa2c7bc`) as expected on a different spec-on verify path.
- **`--draft-depth adaptive` (+ `--draft-depth-load on`): startup refused on Metal.** With
  `kernels: libr4d,libref` and also with `kernels: libr4d,libref,spechub`,
  `radiance: deepseek41: dsp_declare(b, m, ctx) refused (-18)` →
  `E deepseek41: rad_arch_declare returned unsupported`. The ds41 coupled walk requires
  `dflash_couple_propose` to be a declared device op; the Mac `radiance_home/kernels/spechub.so`
  is host-only (4 reference rows, `rad_kernel_reference=1`, no Metal device row) and
  `Builder::op_declared` drops host-only rows on a card. Needs a Metal `dflash_couple_propose`
  row (spechub or libr4d) in a code slice before adaptive depth can run on the Mac.
- **Spec-off wins only haiku.** haiku 18.9→23.0 (+22 %); but 17x23 47.2→23.2, 29x37 28.1→23.2,
  code 51.8→23.0, doc 38.1→20.9; hello parity (23.3 vs 23.1). All hashes = m90.
- **`draft-min-accept: 1.8` (existing block-drafter gate): haiku win, doc misfire.** haiku gates
  off after 2 verifies (ewma 1.50) → 27.0 tok/s (draft 15/4); doc also gates after 2 verifies
  (ewma 1.25, `kAccWarm=2`) and its only probe falls at 128 tokens (end of reply) → 21.4 tok/s
  (draft 35/8). Not committable globally at 1.8; a longer warm window or lower threshold is a
  code follow-up.
- **Combine winners:** none. `spec-ngram` is incompatible with the DSpark head and with adaptive;
  adaptive cannot start; the haiku spec-off win has no per-row config knob except `draft-min-accept`,
  which regresses doc on the 2-verify warm. Baseline stays.

## Reproduce

- Configs: `~/m108/{base,ngram16,adaptive,spec0,minacc}.yaml` (from `~/m103f`/`mup13f` snapshot
  `mac-daily.yaml` with `radiance-home` = `~/mup13f/snap/radiance_home`).
- Rows: `BIN=/Users/hlabs1/mup13f/snap/radiance CFG=~/m108/<cfg>.yaml ~/m104/bat104.sh <tag>
  ~/m108/warm 0`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`; held/quiet
  in `~/m108/warm/<tag>.quiet.json`. Artifacts copied host-side to
  `~/.hermes/cache/scratch/m108/` (base, ngram16, spec0, base2, minacc JSON + quiet).
- `tests/config_test.cpp` pins CLI parse only, not `deploy/mac/mac-daily.yaml`; no test change.

## Files changed

- `docs/reports/108-decode-spec.md` (this report)
- `tasks/108-decode-spec.md` (Result)
- `MEMORY.md` (one slice line)
- No change to `deploy/mac/mac-daily.yaml` (or any code); no kbench, no Mac rebuild for the A/B
  (binary sha256 `0a108b14…` = `~/ai/src/radiance-mac/build/bin/radiance`).

## Gate

Report/task/MEMORY commit `319355c1` gate **`6cb2880a741ce2fa` PASS** (174.3 s, 3 steps:
build-host, build-mac, smoke-mac `radiance-on-mac-ok`; first attempt hit only the known ccache
`__FILE__` tests text/quant/recipe, 4 objects incl. `front_test` rebuilt `CCACHE_DISABLE=1`,
no repo change; fast 201 + unit 196 tests pass, `declare_matrix_test` skipped). No merge.
