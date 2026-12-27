# 157 — verify depth A/B: draft-depth-lawless 4 / 5 with the 156 h16 tile

**Status:** merged · **Size:** S · **Base:** `mac/metal` @ `77d81cd5` (after 156 merge) · **Branch:** `night/157-verify-depth` (tip `d0eaed4b`, review `2026-12-27T23-11-48-896Z-night-157-verify-depth-1798411951598.json` verdict merge, merged into `main`/`mac/metal` at `d0eaed4b`; gate PASS `4c69691cc7129d3f`; NO-CHANGE — lawless 3 stays)

## What

Slice 156 landed the 16-head decode SGMM tile (`ds_attn_dec_sgmm_h16`, gate `M 2..6`): attention at
the M=4 verify band is ~1.03× (noise), but at **M=5 1.31× FOLD / 1.39× KERNEL and M=6 1.44× / 1.55×**
(bit-exact; `docs/reports/156-decode-attn-verify.md`). The daily runs `draft-depth-lawless: 3`
→ **M=4 verify rows** (1 + 3 drafts, `deploy/mac/mac-daily.yaml` line 35: "123 A/B +11–21 %").

Question this slice answers on the merged build, no kernel change: **does a deeper greedy verify
band (lawless 4 → M=5, lawless 5 → M=6) now pay, with the h16 tile making the extra attention
cheap?** If yes, the daily config changes to the winning depth; if no, record NO-CHANGE and keep 3.

## Method (all on `:8020`, one build `77d81cd5`, same window, fresh prefix cache per rep)

- Arms: `draft-depth-lawless` = 3 (current daily), 4, 5 (optionally 6 if 5 is still winning).
  Change only that yaml key per arm; everything else = `deploy/mac/mac-daily.yaml` (port 8020, your
  `build/radiance_home`). `draft-depth-lawless` is valid 1..15 (`tests/config_test.cpp` rejects 16).
- Probes: greedy, temperature 0 — (a) a ~120-token decode probe with ~1–2k-token prompt (e.g. the
  rc2b/151 doc prompt + "Summarize…" or the short novel slice the prior slices used), 3 reps per
  arm; (b) one ~2–3k-prompt coding prompt if cheap. Record per rep: `predicted_n`, `predicted_ms`,
  tok/s, `prompt_ms`, and **tok/step** (predicted_n ÷ decode steps) + acceptance if the log prints it.
- Report per arm: median tok/s, tok/step, step ms (predicted_ms ÷ steps), and the base-vs-arm
  paired delta. Also 2-3 shows of output text: greedy outputs are expected to differ between depths
  (different verify order is fine) — check they're coherent English, not garbled.
- Quality: not a bit-identity slice. If a winning arm is chosen, run the cheap checks the daily
  gates use for config-only changes (e.g. `tools/kbench` not needed; at least the same probes'
  outputs read clean, and `curl :8000/v1/models` + text smoke on the restored daily).
- Rollback is the config value itself (lawless 3).

## Deliverable / acceptance

- A `docs/reports/157-verify-depth.md` with the full table (arm, lawless, M, tok/step, step ms,
  tok/s medians, ±, prompt_ms) and the verdict: **CHANGE** (one arm beats lawless 3 by ≥ 3 % paired
  decode tok/s with clean output and no prompt_ms regression) or **NO-CHANGE**.
- On CHANGE: edit `deploy/mac/mac-daily.yaml` line 35 to the winning value with a short comment
  citing 157; on NO-CHANGE: leave the yaml untouched. Either way the report + Result + one
  `MEMORY.md` line; gate PASS on your final tip; push `fork night/157-verify-depth` (own terminal
  call, askpass, no -f token); no merge.
- Stretch: decode ≥ 61 tok/s on the probe; lawless 5/6 also wins.

## Files (bounded)

- `deploy/mac/mac-daily.yaml` (only on CHANGE), `docs/reports/157-verify-depth.md`,
  `tasks/157-verify-depth.md`, `MEMORY.md`, plus optional probe script under `tools/` only if small.

## Harness (same as 155/156)

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. **The daily `:8000` is UP when you start —
  stop it (lsof -tiTCP:8000 -sTCP:LISTEN | xargs kill) before ANY `:8020` serve/build and leave it
  down at the end; the parent restarts it.** Never touch `:8010`. One engine at a time.
- `:8020` serve: copy `deploy/mac/mac-daily.yaml`, sed port → 8020, sed `radiance-home:` to your
  build's `radiance_home`; run `RADIANCE_HOME=… build/bin/radiance --config <tmp>` from a script
  file (the terminal tool rejects `&` in a foreground command); poll `/v1/models` for 200; kill by
  recorded PID between arms. Build: `scripts/mac/mac-build.sh` from the worktree (the shared tree
  already holds `77d81cd5`; a rebuild should be quick).
- Base tip `77d81cd5` carries gate PASS `bade26ee9621d7ba`; gate your final tip only. Gate:
  `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"
  bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD"`.
  Known ccache `__FILE__` trap: if the ONLY failures are `text_test`/`quant_test`/`recipe_test`,
  rebuild those `.o` with `CCACHE_DISABLE=1` and re-gate; never edit tests.
  If `build-host` is missing in a fresh worktree it is created by the gate (first run ~70 s + build-mac).
- `fork` is GitHub (main repo); `~/.config/codeberg/git-askpass.sh` answers github.com too.
  Commit early; push `fork` with `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh
  GIT_TERMINAL_PROMPT=0`, verify `ls-remote fork refs/heads/night/157-verify-depth` == `rev-parse HEAD`.

## Result

**Verdict: NO-CHANGE** — `deploy/mac/mac-daily.yaml` stays `draft-depth-lawless: 3` (M=4 verify rows);
yaml untouched. On the merged `77d81cd5` build (156 h16 tile), `:8020`, same window, fresh prefix
cache per rep (`cache_n = 0` on all 18 reps), 3 greedy 120-token reps per arm × 2 probes (a: doc
prompt 2346 tok, b: scheduler.cpp coding prompt 2660 tok):

| probe | arm (lawless, M) | tok/s median | paired tok/s median Δ | step ms | tok/step | prompt_ms |
|---|---|---:|---:|---:|---:|---:|
| a | base (3, M=4) | 52.25 | — | 51.0 | 2.67 | 1294.5 |
| a | law4 (4, M=5) | 52.57 | **−0.02 %** (−2.68/+0.84/−0.02) | 55.7 | 2.93 | 1330.2 |
| a | law5 (5, M=6) | 47.50 | **−9.01 %** | 60.2 | 2.86 | 1337.7 |
| b | base (3, M=4) | 43.95 | — | 50.6 | 2.22 | 1444.0 |
| b | law4 (4, M=5) | 41.27 | **−6.25 %** (−11.97/−6.25/−4.33) | 56.1 | 2.31 | 1443.9 |
| b | law5 (5, M=6) | 38.22 | **−11.41 %** | 60.6 | 2.31 | 1467.4 |

- **Bar (≥ 3 % paired decode tok/s better) MISSED** by every arm on both probes (law4 block-median
  +0.60 % on a, −6.09 % on b; law5 −9.10 % / −13.03 %). Arm 6 not run (5 not winning). Step time
  rises +9.8–10.9 % at M=5 and +17.9–19.9 % at M=6 while tok/step gains only +3.9–9.8 % (M=5) /
  +5.8–7.1 % (M=6); prompt_ms flat (paired medians −0.18…+3.35 %); greedy outputs all coherent
  English (samples in the report).
- **One pre-existing crash observed:** an exploratory arm-3 boot segfaulted in `rad::adv_row` via
  `issue_ahead` (`radiance-2026-12-27-164144.ips`, same `adv_row` frame as the earlier 08:37
  report); not reproduced in the 18-rep paired run or an arm-3 rerun. Base binary, no code change.
- Report `docs/reports/157-verify-depth.md`; artifacts `~/m157/` on the Mac; fork
  `night/157-verify-depth`; no merge; `:8020` killed, `:8000` daily left down (parent restarts),
  `:8010` untouched.
- **Gate:** `radiance-mac` **PASS `596845161887598d`** on `9b2524b8` (build-host 197 tests /
  2 skipped after the ccache `__FILE__` trap objects rebuilt with `CCACHE_DISABLE=1`, build-mac,
  smoke-mac `radiance-on-mac-ok`); docs commit after it edits only report/task/MEMORY and is
  re-gated on the final tip.
