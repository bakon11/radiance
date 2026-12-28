# 158 — MoE shared-weight slot GEMV past T=36: the whole sparse band, not just M≤6 single-stream

**Status:** merged · **Size:** M · **Base:** `mac/metal` @ `d0eaed4b` (after 157) · **Branch:** `night/158-moe-slots-wide` (tip `72af35c2`, review `2026-12-28T00-16-09-522Z-night-158-moe-slots-wide-1798414436208.json` verdict merge, merged `f148312b`, gate `b0b9d0947179051b`; non-blocking note: rec158 drop4 manifest overstates the zero-row write check)

## What

The sparse decode-band slot GEMV (`moe_gemm_ggml` slot path, slice 116/149; launcher
`libr4d/r4d_ds41_ggml_metal.mm` ~1251: `if (mt >= 0 && T <= 6LL * top_k && T < 4LL * ne)`) reads
each expert's weights **once** and dispatches the m1/m2/m23/multi cnt template per slot. It is
gated to `T <= 6*top_k` (= 36 on DS41, ne=384, top_k=6) — i.e. a single stream at the M≤6 verify
band.

Concurrency is what that gate excludes: with N streams (each M=4 verify rows) T = 24·N = 48/96/192
for N=2/4/8 → all fall out of the slot path. Slice 153's profile: **N=4 MoE 49.5 ms/step (4.6×
linear)**; RC2 BetterBench: 8-stream aggregate 45.8 tok/s, per-req 15.1 @4 and ~15 @8; the RC3
item is per-request decode at 8 streams (15 vs 11 tok/s) and the tail.

**Goal: widen the sparse slot band so multi-stream decode keeps per-expert shared-weight slots —
extend the gate (and whatever slot/cnt/template bounds the kernel needs) to the whole sparse
routing region `T < 4*ne`, so T = 48/96/192 (N=2/4/8 at M=4) run the grouped path. Target: N=4/N=8
per-request decode and aggregate up ≥10 % in a paired quiet A/B, single-stream unchanged, outputs
exact enough (slot sums differ in order — tolerance like 149: rel_l2 vs libref via kbench and/or
bitdiff against base is not required, but the quality bar is: greedy probes coherent + no
degradation).**

## Where to look

- `libr4d/r4d_ds41_ggml_metal.mm` ~1134–1156 (gated path: `moe_slots && ... T > 3*top_k`) and
  ~1251–1266 (sparse decode-band slot GEMV gate `T <= 6*top_k && T < 4*ne`), ~1271+ tensor fallbacks.
- `libr4d/r4d_ds41_ggml.metal` `gg_dec_moe_gated_iq2/iq3` cnt templates (m1/m2/m23/multi) and the
  slotlist kernel `gg_dec_moe_slotlist`; the 149 slot-list compaction + grid.z=slot indirect launch.
- Slices 116 (`docs/reports/116-*`), 149 (`149-*`), 120, 153 (`153-concurrency.md` next levers:
  "extend M≤6 wave/gated ops to T>6; MoE at N=4 is 49.5 ms (4.6× linear)").
- Rollback: env `RADIANCE_MOE_SLOTS=0` already exists; add a dedicated flag for your new gate if
  the band is widened differently (read once).

## Acceptance

- Launcher gate + kernel bounds proved: a live `:8020` N=4 (and N=8) run shows the slot path
  actually ran for the MoE calls at T=48/96/192 (log/profile detail or row-bench instrumentation,
  like 155's row-selection proof).
- Row bench (commit `tools/bench158.mm` or extend an existing bench): slot path vs base fallback at
  T=48 / 96 / 192 (DS41 MoE geometry, iq2/iq3 experts; medians, same weights) — report the ratio
  and the max abs/rel difference vs the base path (the 120/149 template sums differ in order only).
- Paired quiet `:8020` A/B, same window/build/requests: **N=4 and N=8 aggregate tok/s and
  per-request decode ≥ +10 %** vs `RADIANCE_MOE_SLOTS=0` or the pre-change gate arm; **N=1
  (single-stream) decode within ±1 %** of base; prompt/TTFT per-request no regression; greedy
  probe outputs coherent (expect token-level drift from sum order — state it).
- kbench: commit a fixture (`data/kbench_rows/rec158_*.rkb` + `.md`) that runs the widened slot row
  against libref (tolerance bar stated in the report); regenerate coverage ratchets. Gate PASS on
  the pushed tip; `docs/reports/158-moe-slots-wide.md`; Result in this file; one `MEMORY.md` line;
  push `fork night/158-moe-slots-wide` (own terminal call, askpass, no -f token). **No merge.**
- Stretch: N=4 per-req ≥ 20 %, aggregate ≥ +15 %; N=8 TTFT tail improved (not a bar).

## Files (bounded)

- `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm`, `libr4d/r4d_ds41_ggml_i8.metal`
  only if a shared decl needs it; `tools/bench158.mm`; `data/kbench_rows/rec158_*` + ratchets;
  `docs/reports/158-moe-slots-wide.md`; `tasks/158-moe-slots-wide.md`; `MEMORY.md`.

## Harness (same as 155–157)

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. **The daily `:8000` is UP when you
  start — stop it (lsof -tiTCP:8000 -sTCP:LISTEN | xargs kill) before ANY `:8020` serve/build;
  keep it down the whole window; leave it down at the end (parent restarts).** Never touch `:8010`.
  One engine at a time; check `ps -axo pid,etime,%cpu,command | grep -E 'bench|bin/radiance'`.
- Build from the worktree: `scripts/mac/mac-build.sh` (rsyncs --delete into `~/ai/src/radiance-mac`;
  ~2 min incremental). `:8020` serve from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020 and
  `radiance-home:` to your `build/radiance_home`), started from a script file with nohup (the
  terminal tool rejects `&` in a foreground command); poll `/v1/models`, kill by PID between arms.
  Concurrency probes: N parallel streaming requests via threads/curl (153/157 harnesses did this).
- Base tip `d0eaed4b` carries gate PASS `4c69691cc7129d3f` — gate your final tip only:
  `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun
  /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD"`.
  ccache `__FILE__` trap: if the ONLY failures are text_test/quant_test/recipe_test, rebuild those
  three `.o` with `CCACHE_DISABLE=1 cmake --build build-host -j8` and re-gate; never edit tests.
  Fresh worktree: the gate creates `build-host` (first run ~70 s + build-mac).
- `fork` = GitHub (main repo); askpass handles github.com. Commit early; push with
  `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0`, verify ls-remote ==
  rev-parse HEAD. Artifacts under `~/m158/` on the Mac.

## Result

**Verdict: met (bars and stretch); gate-scope note: slot band widened to 64 token rows inside
`T < 4*ne`, not the literal full `T < 4*ne`.** `libr4d/r4d_ds41_ggml_metal.mm` moved the sparse
slot GEMV gate before the NAX prefill tile and widened it from `T <= 6*top_k` (36) to
`T <= 64*top_k` (384; 64 token rows, still `T < 4*ne`, `T < 0x10000` for the 16-bit slot-list
packing); `RADIANCE_MOE_SLOTS_WIDE=0` restores the old gate, `RADIANCE_MOE_SLOTS=0` still
disables slot-list compaction (smoke 4 concurrent requests clean). No kernel change needed
(`multi` already handles cnt>4); `libr4d/r4d_ds41_ggml.inc` `moe_gemm_ggml_dec256` M 1..6 → 1..64.

- **Live proof:** `RADIANCE_MOE_SLOTS_DBG=1` on the quiet `:8020` A/B new arm logged slot path
  `list=1` for **T=48 (4×), T=96 (6×), T=192 (3×)** (plus T=24/72/102/120/126/132/144/168/252/
  264/270); base arm (`WIDE=0`) logged only T=24. T=192 = 8-stream M=4 verify (32 rows×6).
- **Row bench `tools/bench158.mm`** (medians 7×12, same weights; slot `gg_dec_moe_slg(g)`
  indirect grid.z vs base scalar at T=48 / NAX 64-tile at T=96/192; DS41 down 5120×2304,
  gate_up 4608×5120, iq2/iq3): down_iq2 1.079× / **3.188×** / **2.886×** (T=48/96/192),
  down_iq3 1.055× / **3.306×** / **2.990×**, gate_up_iq2 1.121× / **3.517×** / **3.293×**,
  gate_up_iq3 1.089× / **3.656×** / **3.348×**; rel_l2 vs base 2e-5–6e-5 at T=48 (scalar f32
  order) and 8.7e-4–3.2e-3 at T=96/192 (NAX half-staged tile), maxabs up to 32, bitdiff stated
  sum-order+half drift, nonfinite 0. Context T=384 2.47–2.98×, T=768 uniform 1.85–2.22×.
- **Quiet `:8020` paired A/B** (same binary/config: `max-num-seqs: 8` in both arms, greedy
  128-tok, `WIDE=0` vs default, one boot/arm, 3 rounds): **N=4 per-req 9.39→13.58 tok/s
  (+44.6 %), agg 34.74→49.98 (+43.9 %)**; **N=8 per-req 5.52→6.88 (+24.5 %), agg 41.85→51.77
  (+23.7 %)** (bars ≥+10 % and stretch met). **N=1 step 48.68→48.77 ms (+0.19 %, within ±1 %)**;
  tok/s 37.92→39.03 (+2.9 %, draft acceptance drift on same prompt, path unchanged).
  prompt_ms N=4 309.0→309.4 (+0.15 %), N=8 375.9→375.9 (+0.01 %), N=1 243.2→167.3 (−31 %);
  TTFT N=4 546.0→471.2 (−13.7 %), N=8 651.6→666.5 (+2.3 % median, tail max 720.1→666.7
  −7.4 %; arrival-batch 1+7 vs 2+6 split). Outputs coherent; no cross-arm md5 matches (stated
  slot sum-order token drift). One transient retried N=4 r2 round in arm B (engine restart).
- **Why cap 64 token rows:** uncapped `T < 4*ne` first A/B regressed N=8 7-request prompt
  prefill (T~954, skewed routing) prompt_ms 503 vs 376 (+34 %) — `multi` re-decodes a hot
  expert per 4-token chunk while NAX skips empty experts; cap restores prompt parity and still
  gives N=2..8 M=4 decode 2× margin (up to N=8 M=8).
- **kbench:** `data/kbench_rows/rec158_slots_wide.rkb` + `.md` (+ coverage ratchets
  `kbench_rows_rec158_slots_wide_{libr4d,libref}.txt`), 4 cases T=48/96/192 iq2/iq3 token +
  sorted drop4: **14 checked, 14 passed, worst rel_l2 3.491e-05** (tol 3e-2), reached
  `moe_gemm_ggml_dec256`; rec116 8/8 7.785e-5, rec113 8/8 1.652e-5, rec97 4/4 1.886e-2.
- Report `docs/reports/158-moe-slots-wide.md`; artifacts `~/m158/` on the Mac; fork
  `night/158-moe-slots-wide`; **no merge**; `:8020` killed, `:8000` daily left down (parent
  restarts), `:8010` untouched.
- **Gate:** `radiance-mac` **PASS `c7cb49ed9ad7cbe9`** on `fd8a5721` (build-host 197 tests /
  2 skipped after ccache `__FILE__` trap objects rebuilt with `CCACHE_DISABLE=1`, build-mac,
  smoke-mac `radiance-on-mac-ok`); docs commit after it edits only report/task/MEMORY and is
  re-gated on the final tip.
