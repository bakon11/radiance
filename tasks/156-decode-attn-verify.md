# 156 — decode verify attention: share the key sweep across the M verify rows

**Status:** done (partial — M=4 bar missed) · **Size:** M · **Base:** `mac/metal` @ `f3ae9dcd` (after 155) · **Branch:** `night/156-decode-attn-verify`

## What

Single-stream decode on the Mac daily is 58.6 tok/s (RC2 BetterBench); the RC3 decode target is
70+. In the spec-ON verify band the daily runs M=4 rows (1 + draft-depth-lawless 3) through
`attn_sparse_sink_fold` → `ds_attn_dec_sgmm` (+ merge).

Geometry (libr4d/r4d_ds41_attn_metal.mm, `attn_dec_splits`; libr4d/r4d_ds41_attn.metal ~4140):
M rows × (H/8) head groups × splits threadgroups; at M=4, H=64, splits=16 → 512 threadgroups.
Every (row, head-group) re-sweeps the same KV cache rows: the 4 verify rows are 4 consecutive
positions reading the same window + selected blocks (MLA: all 64 query heads share one latent
KV), so the key sweep is issued 4× (rows) × 8 (head groups) for the same bytes.

**Goal: restructure the decode SGMM so one key sweep serves all M verify rows (M ≤ 6 band) —
e.g. one threadgroup handles 8 heads × M rows for its split, loading each key block once and
running the M × 8-head QK^T / PV tiles from registers — cutting decode attention at the M=4
verify band ≥ 1.35× (kernel + merge total, committed row bench), with a paired quiet A/B step
gain and exact-enough outputs. Stretch: ≥ 2× attention, step ≥ 4 %.**

## Where to look

- `libr4d/r4d_ds41_attn.metal` `ds_attn_dec_sgmm` (~4746) and `ds_attn_dec_sgmm_merge` (~4799),
  `DsSgmmSh`/`DS_SGMM_*` (~4184); `libr4d/r4d_ds41_attn_metal.mm` launcher (`attn_dec_splits`
  ~668, dispatch ~946, part buffers `attn_dec_parts_max` ~697).
- Prior slices: `docs/reports/121-attn-decode-sgmm.md`, `docs/reports/140-*`, `docs/reports/151-decode-attn-glue.md`
  (151 says the remaining attention cost is split bookkeeping/key decode + merge tail and names
  this structural lever: "share key sweeps across the verify rows or a 16-head tile").
- Row bench templates: `tools/bench141.mm`, `tools/bench150.mm` (same-process old/new `.metal`
  loading, medians, BITDIFF); commit a `tools/bench156.mm` if you build a new one.
- The M=4 verify band is `RADIANCE_ATTN_DEC_SPLIT` (140) default policy; keep an env rollback for
  the new kernel path (e.g. `RADIANCE_ATTN_DEC_ROW=0`) and prove the default-on path is what ran.

## Acceptance

- Committed row bench (`tools/bench156.mm`, loads the committed `.metal` by sha256) at the DS41
  decode geometry M=4, H=64, hd=512(+rope 64), the lf8/fold path the daily uses, splits=16:
  **new kernel+merge total ≥ 1.35× faster** than base (base = `f3ae9dcd` `.metal`), outputs
  within the fixture tolerance (report the bitdiff or max abs/rel diff).
- Paired quiet `:8020` A/B (same window, base vs slice build; `RADIANCE_ATTN_DEC_ROW=0` arm for
  base is fine if the kernel is the only change): M=4 verify decode step is **≥ 2 % faster**
  (predicted_ms per token or step ms, median of ≥3 reps) and greedy text matches the base
  output on the same probe prompts (or the exactness bar you prove — if tokens differ, say so
  and bound the difference like 151 did with rel_l2 / kit tolerance).
- kbench: a committed fixture (`data/kbench_rows/rec156_*.rkb` + `.md`) that runs the new row(s)
  and compares against libref; quote the replay command and worst rel_l2; coverage ratchets
  regenerated (`--coverage-write`).
- Gate PASS on the pushed tip (`radiance-mac`; same command as 155, ccache env note below);
  report `docs/reports/156-decode-attn-verify.md`; Result in this file; one `MEMORY.md` line.
- Push only `fork night/156-decode-attn-verify` (its own terminal call, no `-f` token on that
  line). **No merge.**

## Stretch (not acceptance)

- ≥ 2× attention row bench; decode step ≥ 4 %; single-stream decode ≥ 61 tok/s on the same
  probe family; 16-head tile (two head groups per TG) as well.

## Files (bounded — whichever survive)

- `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`, `libr4d/r4d_ds41_elem.h` (only
  if a launcher decl changes)
- `tools/bench156.mm`, `data/kbench_rows/rec156_*.rkb` + `.md`,
  `data/kbench_rows/kbench_rows_kernels_libr4d.txt` (coverage ratchet)
- `docs/reports/156-decode-attn-verify.md`, `tasks/156-decode-attn-verify.md`, `MEMORY.md`

## Harness

- **Mac daily `:8000`: parent leaves it UP; stop it (lsof -tiTCP:8000 -sTCP:LISTEN → kill) before
  ANY `:8020` serve or build, keep it down the whole window, do not restart it — parent restarts
  it after you finish (fact 2035).** Only one engine at a time. Never touch `:8010`.
- Mac: `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Shared build tree
  `~/ai/src/radiance-mac` (mac-build.sh rsyncs --delete into it); `RAD_WITH_FFMPEG=AUTO`, `~/ff`
  exists. Rebuild: `scripts/mac/mac-build.sh` from your worktree (~2 min).
- Base tip `f3ae9dcd` already carries a PASS gate on `radiance-mac` (digest
  `3ca90ab9a5555e14`) — no separate pre-gate needed; gate your final tip only.
- Gate (from the worktree root): `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1
  CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun
  /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD"`. Known
  ccache `__FILE__` trap: if the first gate fails only `text_test`/`quant_test`/`recipe_test`,
  delete those 3 `.o` under `build-host/tests/CMakeFiles/rad_suite_*` and rebuild with
  `CCACHE_DISABLE=1 cmake --build build-host -j8`, then re-gate (no test edits).
- `:8020` serve: copy `deploy/mac/mac-daily.yaml`, sed port → 8020 (`sed -E
  's/^([[:space:]]*)port: [0-9]+/\1port: 8020/'`) and the `radiance-home:` line to your built
  `build/radiance_home`; run `RADIANCE_HOME=… build/bin/radiance --config <tmp>` in the
  background of a script file (the Hermes terminal tool rejects `&` in foreground commands),
  poll `/v1/models` for 200, kill by the recorded PID. Profile rows: add `profile-ops: true`
  under the model block and export `RADIANCE_PROFILE_EVERY=1` (documented perturbation: not
  comparable with unprofiled runs — for attribution only).
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture data/kbench_rows/<f>.rkb
  --all-rows --coverage data/kbench_rows`; record with `-m <model.rad> --op <op> --max-tok N
  --max-cases 1 --record …` (model `/Users/hlabs1/ai/models/radiance-ds41/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`).
- Commit early and often; push `fork night/156-decode-attn-verify` with askpass
  (`GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0`), verify ls-remote.

## Result

**Verdict: PARTIAL — M=4 ≥ 1.35× and step ≥ 2 % MISSED; kernel bit-exact, default on behind
`RADIANCE_ATTN_DEC_ROW=0`, M=5/M=6 1.31–1.55×.**

- **Premise corrected by probe.** `RADIANCE_ATTN_DEC_ROW_DBG=1` prints the verify rows' topk
  equality on live `:8020` requests: `M=4 rows-equal=0 of 3` / `1 of 3` on 64/64 calls — the
  rows' selections differ, so the row-shared selected sweep never shares. A row-sharing kernel
  (`ds_attn_dec_sgmm_rows`, 4 rows × 8 heads, 256 threads) measured **0.60–0.80×** in
  `tools/bench156.mm` and was dropped for the head tile.
- **Shipped:** `ds_attn_dec_sgmm_h16` (16 heads per 128-thread / 4-simdgroup threadgroup, one key
  sweep + block-table lookup per 16 heads, shared key-matrix and V loads, split's key offsets
  precomputed in threadgroup memory — key+koff were 42 % of the slice-121 kernel), parts layout
  and fold merge unchanged, host gate S==1 M 2..6 H%16==0 splits=min(16, 2·slice-121)≥8,
  rollback `RADIANCE_ATTN_DEC_ROW=0` (default-on path proven by the DBG probe on `:8020`).
- **Row bench** (`tools/bench156.mm`, base sha `e3a7c183…` vs tip `ec0864dc…`, M=4 H=64
  win=128 topk=512 ratio=2 lf8=1 s16, medians 5×20):
  M=4 FOLD 0.0590→0.0565 ms **1.043×**, UNFUSED 0.0568→0.0551 **1.031×**, KERNEL
  0.0447→0.0433 **1.032×**, bitdiff **0/131072**; band M=2/3 ~1.03×, **M=5 FOLD 0.0776→0.0592
  1.31× (KERNEL 1.39×)**, **M=6 FOLD 0.0900→0.0626 1.44× (KERNEL 1.55×)**, bitdiff 0 all rows.
  Ablations on base: no key 0.819×, no koff 1.18×, no QK 0.86×, no PV 0.81×; h16's 2× per-warp
  chain + half the threadgroups eat the key+koff save at M=4 (~1.03× ceiling in this shape).
- **Quiet `:8020` A/B** (same build, `RADIANCE_ATTN_DEC_ROW=0` vs default, 4×120 greedy tokens,
  daily `:8000` down): old 2.752–2.761 s, new 2.752–2.761 s (43.60 tok/s), **content md5
  `4a205da2d96f7a8742c0b16ebf7bdbe3` identical both arms**; step Δ **0.0 %** (misses ≥2 %).
- **kbench:** `data/kbench_rows/rec156_attn_dec_h16.rkb` (+ `.md`, 74 cases, libref oracle),
  replay libr4d+libref **144/144 pass, worst rel_l2 4.236e-04**; coverage ratchets committed,
  kernel ratchet unchanged; rec140 still 12/12 (5.307e-05).
- **Gate:** `radiance-mac` **PASS digest `ffea16f142847eaa`** on `dd62895b` (build-host 197 tests / 2 skipped, build-mac, smoke-mac `radiance-on-mac-ok`); default-on branch proven on that build by `RADIANCE_ATTN_DEC_ROW_DBG=1` printing `dec rows sel: M=4 rows-equal=0 of 3` during a live `:8020` request. Commit after the gate edits docs only.
- Report `docs/reports/156-decode-attn-verify.md`; fork `night/156-decode-attn-verify`; no merge;
  `:8020` killed, `:8000` left down, `:8010` untouched.
