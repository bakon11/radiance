# 174 — drafter `moe_gemm_q` at ~340 GB/s (1.57 ms, 6 calls) → bandwidth lever

**Status:** merged · **Size:** M/L · **Base:** `main` @ `6a482760` (rc4 + 167..173) · **Branch:** `night/174-drafter-moeq` (MET, tip `50bb16f1`, review merge, merged `efc1ac9a`, gate `93ac7d385a097bf5`)

## What

RC5 decode kernel work. RC4 daily 67.2 tok/s; after 171 (+1.46 %, step 45.0 ms probe,
59.95 tok/s). 167 family table: **`moe_gemm_q` (drafter, DSpark MoE mxfp4) 1.57 ms over 6 calls,
~340 GB/s** — the only big family far off the ~645–800 GB/s the others reach
(`logits_gemm_ggml` 645, `moe_gemm_ggml_gated` ~800). 161: 6 calls, 1.55 ms, 258 (per-call
bytes/MB — verify). 168 8-slot: 5.6 calls → 11.1 ms at 8 slots (×2!) so it also matters for the
8-slot per-req decode. 167 candidate (c): "drafter `moe_gemm_q` ~0.7 ms".

**Do:** map it (≤25 min): find the Metal `moe_gemm_q` implementation (grep in
`libr4d/r4d_ds41_moe.metal`, `r4d_ds41_ggml*.metal`; the HIP twin is `libr4d/r4d_moe.hip:715+`
`moe_gemm_q_body` / `moe_gemm_q_kernel` — with mod4 expert classes), read the launcher
(libr4d/*.mm) and the drafter call site (3 layers, 6 calls per step — 2 per layer: gate/up and
down?). Why only 340 GB/s: expert scatter/gather (per-token expert rows), uncoalesced weight
reads, mxfp4 dequant cost, too few threadgroups per call (occupancy wave), the mod-4 class
table, or a per-call grid cap. Then ONE lever toward ≥ 550–650 GB/s (≈ 0.8–1.0 ms/step):
coalesce the expert row reads / widen the per-TG tile, raise occupancy (split-K/split-row grid),
or fix the class table if it serialises. Keep a rollback env flag if risky
(suggest `RADIANCE_DRAFTER_MOEQ=0`).

## Bar

- Quiet `:8020` same-build paired A/B (doc probe 120 tok greedy × 3 fresh reps): `moe_gemm_q`
  family **≥ 40 % faster** and step **−0.5 ms or more** (target −0.7), decode **+1.1 % or more**;
  tok/step equal; md5 identical across reps (or honest drift — acceptance counts will show if
  the drafter changed; state draft accepted/total per rep); 4-doc + image smoke; rec174 kbench
  fixtures + floors equal base if MSL math changed (aim bit-exact; dequant order may change
  last-ulp — measure).
- Report `docs/reports/174-drafter-moeq.md`, Result in task, append ONE MEMORY line (never
  rewrite MEMORY.md), gate PASS on final tip, push fork `night/174-drafter-moeq` (own call,
  askpass, no -f). **No merge.** Hard stop 110 min; NO-CHANGE with the measured map is valid.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` UP (main `6a482760`,
  4 slots) — stop before serving `:8020`, leave DOWN at the end (parent restores). Never touch
  `:8010`. One engine at a time. Build `scripts/mac/mac-build.sh` from the worktree. `:8020`
  from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to
  `build/radiance_home`), poll `/v1/models`, kill by PID. Artifacts `~/m174/`; 167/171 probe
  scripts and numbers in `~/m167/`, `~/m171/`. Check for stray spinning bench processes first
  (`ps aux | grep bench`) — 172/173 left deadlocked GPU benches around.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line (even in a chain); push
  the branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/174-drafter-moeq`
  == `rev-parse HEAD`.

## Result

**MET.** Mapped the drafter MoE (`moe_gemm_mxfp4a8` → `ds_moe_gemm_mxfp4` in
`libr4d/r4d_ds41_moe.metal`; launcher `r4d_rad_moe_mxfp4` in `r4d_ds41_moe_metal.mm`; DSpark 3
stages × gate_up/down = 6 calls/step, T=15 slots: gate_up N=4608 K=5120 parts=2 token, down
N=5120 K=2304 sorted, pointer-table weights, 4–8 live experts). Engine ablations show it is
**instruction-bound**, not bandwidth-bound: forcing all rows to expert 0 only −4 %; replacing the
E4M3 lookup + `ds_e2m1` with casts halves time (370→196 / 160→80 µs); vectorised activation loads
no change; arithmetic E4M3 decode worse. New `ds_moe_gemm_mxfp4_v`: two adjacent output columns a
thread (shared activation lookup) + 16-entry E2M1 level table in 64-byte threadgroup memory,
bit-identical; rollback `RADIANCE_DRAFTER_MOEQ=0`, gated `N % 128 == 0`. Same-build profile pair:
gate_up 376.8→201.6 µs, down 158.8→80.8 µs, **family 1.607→0.847 ms/step (−47.3 %)**. Quiet
`:8020` paired A/B (doc 120 tok greedy ×3, `~/m174/out_ab`): off step 44.5/45.2/45.0 ms, tok/s
59.92/60.32/59.28 → on 43.7/44.5/44.3 ms (med **−0.7 ms**), 60.97/61.32/60.24 tok/s (med
**+1.75 %** block, per-rep +1.75/+1.66/+1.62 %), tok/step equal, **md5 identical per rep**
92257d74/53010bc8/93ae9b85, draft 139/74,136/75,137/74 identical. Smoke 4 docs + image Red; no
MSL math change → no rec174 (`kernels_moe.rkb` 816/818, 2 pre-existing rope_table/sample_penalties,
no case reaches this row; floors untouched). Report `docs/reports/174-drafter-moeq.md`; artifacts
`~/m174/`; `:8020` killed, `:8000` left down, `:8010` untouched. Gate 1eafe0752b34097a PASS on 9b1b64a7 (docs-only digest commit re-gated on final tip); fork
`night/174-drafter-moeq` pushed; no merge.
