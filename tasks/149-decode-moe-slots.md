# 149 — decode: MoE per-expert slot grouping (verify band M=1+depth)

**Status:** done — bar missed: MoE family ~4–10 % (goal ≥25 %; stretch ≥35 % missed), step −2.77 % / battery +3.17 % (spec-ON), spec-OFF +0.08 % · **Size:** L · **Base:** `mac/metal` @ `9c5c5612` (rebased clean from `21e556af`) · **Branch:** `night/149-decode-moe-slots`

## What

RC1 single-stream decode is 55.5 tok/s combined (BetterBench quick; spec ON: DSpark 5 drafts,
adaptive depth, `draft-depth-lawless 3`, acceptance 48 %). Step budget ~50.4 ms at ~2.9 tok/step
(`docs/plans/decode-halving.md` §2, 143): **`moe_gemm_ggml` (iq2/iq3 gate_up + down) is the
biggest family (~27 %, ~19.9 ms in the 95/96 profile; re-measure at tip)**, then `gemm_nt_ggml`
12 %, `attn_sparse_sink` 9 %, `mhc_mix` 5.87 ms (11.6 %). The MoE decode kernel works per routed
row (rows = M × top_k padded), re-reading each expert's weights for every row that hits it.

Research (rc2-roadmap): per-expert slot grouping — build `slots[] = (expert, start, cnt)` per
layer, grid over a *slot* (not a routed row), kernel carries 1–2–3–4 tokens in registers so the
weight is read once per expert and no row is padded (general MoE-inference technique, as in
mlx-serve #1553 "run a whole decode batch on the fused mxfp4 MoE" and llama.cpp's MoE decode).
Decode batch is M = 1 + draft depth (greedy M=4; adaptive up to 5–6): most experts receive
>=2 rows from the same sequence — grouping them is pure win when hits cluster.

**Goal: cut the MoE decode family ≥25 % (stretch ≥35 %) at the spec-ON step without changing
output (byte-identical preferred; association drift allowed only with recorded hashes) and
without regressing spec-OFF decode >2 %; report a committed step-time bench + profile.**

## How

1. Quiet `:8020` DECODE profile at the tip (spec ON, ~22k ctx and a short prompt; temp yaml
   `profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`, `max_tokens` small): per-call MoE rows (calls
   per step, M, rows, experts touched, rows/expert for the verify band) and the family total.
   Also take the spec-OFF band for the regression check.
2. Quantify the grouping win first with a committed row bench (`tools/bench_moe_decode.mm`, real
   shapes, command in the report) — slots (expert, start, cnt) built on host, grid.z = slot, each
   slot reads its expert once and loops its cnt tokens in registers. Bench old vs new at M=4 and
   M=1.
3. Wire behind an env rollback knob (default on) with the old path intact for shapes outside the
   band; add a kbench fixture that runs the new kernel and compares values (worst rel_l2 quoted).
4. Quiet `:8020` step-time A/B (committed `tools/bench*.mm` or profile family table) + engine
   content check: 22k spec-OFF md5 and spec-ON short answers same as base (or record new).
5. kbench floors (`rows_ggml`, `rec78`, `rec91c_attn` 144/144, `m3` 56/56, `rec74 --op index`
   10/10, `rec93b`, `rec97`, `rec113`, `rec116`, `rec121`, `rec140`, `rec141`), report
   `docs/reports/149-decode-moe-slots.md`, Result in this file, one MEMORY.md line, gate PASS on
   pushed tip, push `fork night/149-decode-moe-slots`, **no merge**.

## Acceptance

- MoE decode family −25 % at the spec-ON step (stretch −35 %) vs same-window base; spec-OFF no
  regression >2 %; whole step profile improved; content determinism recorded (md5 both arms);
  kbench floors; new kernel has a fixture; gate PASS on pushed tip.

## Stretch (not acceptance)

- Combined decode ≥70 tok/s on the next BetterBench quick (from 55.5).

## Harness

- **fact 2035: `:8000` daily DOWN while any `:8020` serves** (stop listener, keep down whole
  window, restart once at end from `~ai/src/radiance-mac-daily`:
  `RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash scripts/mac/serve-mac-daily.sh 8000`,
  ~50 s, /v1/models + smoke `Reply with exactly: back online.`).
- Serve `:8020`: temp copy of `deploy/mac/mac-daily.yaml`, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\1port: 8020/'`, run `~/ai/src/radiance-mac/build/bin/radiance
  --config <tmp>` in background, poll /v1/models ≤360 s, kill by PID. Profile adds
  `profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`.
- Shared tree `~/ai/src/radiance-mac`; `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh`.
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture <rkb> --all-rows [--report]`.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>`
  (`text_test`/`quant_test`/`recipe_test` `__FILE__` trap → `CCACHE_DISABLE=1` those `.o`).
- **LEASE: poll `/home/don/.hermes/cache/scratch/mac_free_148` (60 s) before ANY Mac work; host
  work first; touch `mac_free_149` when completely done.** Rebase onto mac/metal on a clean tree
  before your Mac turn if the tip moved; abort on conflict and note it. `git push` alone, no `-f`.
- **DEADLINE 06:00 CST 2026-12-27 (hard): report + gate + push by 05:30 CST. If your Mac turn
  starts after 04:00, do the smallest complete lever; if the flag hasn't arrived by 04:30, note
  blocked, touch your flag, report.**
- Do NOT cite TensorFold. Commit early.

## Result (149)

- **Result:** base already carries slice 116's per-expert slot grouping (M=4 gated 0.1814 ms/call
  == profile ~0.182), so the brief's per-routed-row premise is stale. 149 adds GPU slot-list
  compaction (`gg_dec_moe_slotlist`, parallel 32-thread prefix → `slots[]` + indirect args),
  `gg_dec_moe_slg/slgg_*` kernels on `grid.z = nslots` via `dispatchThreadgroupsWithIndirectBuffer`,
  and a 16-B aligned `uint4` bf16 x load (`as_type<<16` == `gg_bf2f`) — bit-identical arithmetic,
  gated `T > 3*top_k` (M ≥ 4; M=1..3 keep 116 grid), rollback `RADIANCE_MOE_SLOTS=0`.
  Row bench `tools/bench_moe_decode.mm` (committed; `.metal` sha256 `77e3701f…a234d80`), M=4
  14 slots: gated iq2 0.1744 → 0.1723, iq3 0.1850 → 0.1863, down iq2 0.1033 → 0.0948,
  down iq3 0.1072 → 0.1035 ms (bitdiff 0 everywhere); vs pre-change base old (0.1814 / 0.1884 /
  0.1056 / 0.1091) = **−5.0 / −1.1 / −10.2 / −5.1 % → family ≈ −4…−10 % — bar ≥25 % MISSED**
  (stretch ≥35 % missed). Quiet `:8020` same-binary A/B (old `RADIANCE_MOE_SLOTS=0` vs new):
  step `decode_step_seconds_recent` 0.052333 → 0.050886 s (**−2.77 %**), `decode_tokens_per_second`
  46.35 → 49.83, battery 53.87 → 55.58 tok/s (**+3.17 %**), draft 330/accepted 186 unchanged;
  `~/m149/base` snapshot (mac/metal @9c5c5612, own plugins): 55.41 tok/s, step 0.051675 s
  (hello/doc md5 differ — boot-dependent spec-ON content per 147; paired arms matched).
- **Spec-OFF:** `num-speculative-tokens: 0` + `draft-hybrid: off` + `draft-depth: fixed` +
  `draft-coupling: off` (adaptive keys refuse with depth 0): old 0.038663 s/step, 25.645 tok/s,
  26.73 tok/s battery; new 0.038693 s (+0.08 %), 25.638 tok/s, 26.71 tok/s → **no regression
  >2 %**; content md5 identical both arms (doc `29b3ce6a`, hello `a771e398`; 29x37 `390e9825`,
  haiku `b9744b10`, 17x23 `78fde286`, code `c2f6cbc4`), `draft_tokens_total` 0,
  unspeculated rows 294.
- **Exactness/kbench:** `data/kbench_rows/*.rkb` all pass: **rec116_slots 8/8 rel_l2
  7.785e-05** (fixture for the new kernel path), rec113_dec256 8/8, rec121 8/8, rec122 64/64,
  rec138_fuse 14/14, rec138_pcn_hc3 4/4, rec140 12/12 (2 vacuous), rec141 14/14,
  rec145_index_gather 80/80 exact, rec78 40/40, rec93b 16/16, rec97 4/4 (rel_l2 1.886e-2);
  named floors rows_ggml / rec91c_attn / m3 / rec74 fixtures are not in this tree (`find` empty).
- **Determinism:** old/new arms byte-identical content md5 (spec ON and OFF); bench bitdiff 0
  all cases; gate build-mac + smoke-mac ok.
- **Gate:** code commit `a6f661ec` gate **`69fbf3fb78ca8d77` PASS** (build-host 677.2 s, 197
  tests / 2 skipped; build-mac 5.1 s; smoke-mac `radiance-on-mac-ok`; evidence
  `2026-12-27T09-38-18-290Z-radiance-mac-69fbf3fb78ca8d77.json`). Report
  `docs/reports/149-decode-moe-slots.md`.
- **Mac state:** `:8020` killed (no listener), `:8000` daily restored from
  `~/ai/src/radiance-mac-daily` + smoke, lease `mac_free_149` touched; fork
  `night/149-decode-moe-slots` pushed without `-f`; **no merge**.
