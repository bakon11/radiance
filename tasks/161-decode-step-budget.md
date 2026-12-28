# 161 — single-stream decode step budget at M=4: measure it unperturbed, then cut the biggest item

**Status:** ready · **Size:** M · **Base:** `mac/metal` @ `f5a03ba7` (after 160 merge) · **Branch:** `night/161-decode-step-budget`

## What

RC3 item 2: single-stream decode **58.6 tok/s → 70+**. What we know:

- Step time at the daily M=4 verify band ≈ **51 ms**, ~2.67 tok/step → ~19 ms/token (157's
  lawless-3 A/B: 52.25 and 43.95 tok/s on two probes).
- The profiler path (`profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`) **disables drafting** on
  this build (1 tok/step; 158 tokens → 158 tables), so the M=4 verify band has never been
  attributed per family; at M=1 (no drafts) step is ~23–27 ms with a ~20 ms "outside the families"
  remainder (151), and attention at M=4 is only ~2.5 ms (157). Attention avenue is closed (156
  reverted); MoE at M=4 estimated 7–13 ms.
- The 160 profile method does not apply to decode (prefill only).

**Goal:** get an unperturbed marginal-cost map of the 51 ms verify step, then cut the largest
resolvable item. Target ≥ +5 % decode (≥ 61.5 tok/s; stretch +10 % / 65+; 70 is the RC3 goal but
not this slice's bar). NO-CHANGE with the map is a valid result if nothing is resolvable in time.

## Method (pick and combine)

1. **Marginal cost by flag ablation (unperturbed, preferred):** on quiet `:8020`, same build,
   paired arms that turn one family's rollback flag off and back on, same greedy probe (120 tokens
   × 3 reps, fresh prefix): e.g. `RADIANCE_MOE_SLOTS=0`, `RADIANCE_MOE_SLOTS_WIDE=0` (no-op at
   M=4), the dense/attn/mhc rollback flags (`RADIANCE_DENSE_F32_NAX=0`, `RADIANCE_MHC_*`,
   `RADIANCE_ATTN_*`, `RADIANCE_DENSE_BF16_NAX=0`, `RADIANCE_MHC_WIDE_R2=0`), `--spec-ngram`/draft
   flags off to see the draft share. Δ step ms per family = its marginal cost (a disabled family
   may take a slower path — report both direction signs carefully; it bounds, not exact).
2. If a flag is a bad proxy, time per-op with the engine's own timing hooks **without**
   profile-ops' sync (read `core/diag/*` and `core/engine*.cpp` for an existing optional per-op
   timer; the bug that profile-ops stops drafting at M>1 may itself be a 3-line fix in the profile
   path — if so fix it, it is a measurement-tooling win).
3. Then pick the biggest family that has a real lever (not attention: closed): candidates are the
   MoE slot GEMV at M=4 (cnt templates / 2-row register sharing / q128 decode tile) or the
   20 ms non-family host work (encode/dispatch/commit count, per-layer syncs, batch build,
   sampling) — whichever the map says actually costs.
4. Implement ONE lever with a rollback env flag; measure paired quiet `:8020` A/B (flag off vs
   default, same build/probe): **≥ +5 % tok/s (stretch +10 %), step ms down, tok/step unchanged
   ±2 %**, greedy outputs coherent (+ md5 if exact), kbench rec161 fixture if a kernel changed
   (bit-exact or bounded rel_l2), decode L1 unchanged elsewhere.

## Acceptance

- Marginal-cost table (family / flag / Δstep ms / Δ tok/s / direction caveat) in the report.
- One lever (or honest NO-CHANGE), paired A/B numbers, quality/exactness notes, rollback flag.
- Report `docs/reports/161-decode-step-budget.md`, Result in task file, one `MEMORY.md` line,
  gate PASS on final tip, push `fork night/161-decode-step-budget` (own call, askpass, no -f).
  **No merge.**

## Files (bounded)

- `libr4d/r4d_ds41_*.metal` / corresponding `_metal.mm` launcher for the chosen lever,
  `core/*` only if the lever is host glue, `tools/bench161.mm` only if needed, rec161 fixture +
  ratchets if a kernel changed, report/task/MEMORY.

## Harness (same as 155–160)

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is DOWN now (parent left it
  down) — leave it down. Never touch `:8010`. One engine at a time; `ps -axo
  pid,etime,%cpu,command | grep -E 'bench|bin/radiance'` before arms.
- Build: `scripts/mac/mac-build.sh` from the worktree (rsyncs --delete to `~/ai/src/radiance-mac`).
- `:8020` from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, sed `radiance-home:` to your
  `build/radiance_home`), started from a script file with nohup (terminal rejects `&` in
  foreground); poll `/v1/models`; kill by PID. Artifacts `~/m161/`.
- Gate on final tip: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: if ONLY text/quant/recipe/trigger
  tests fail, rebuild those `.o` with `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate.
- `fork` = GitHub; askpass handles github.com; verify `ls-remote fork
  refs/heads/night/161-decode-step-budget` == `rev-parse HEAD`. **Hard stop 100 min**: if the
  lever is not converging at 70 min, land the map + NO-CHANGE with gate+push.
