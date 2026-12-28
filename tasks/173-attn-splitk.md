# 173 — decode attention: split-K matmul2d tile (16x32x32, the 6–8× MMA lever) for `ds41_attn_sparse_sink_fold`

**Status:** merged · **Size:** L · **Base:** `main` @ `392cbda4` (rc4 + 167..172) · **Branch:** `night/173-attn-splitk` (NO-CHANGE, tip `5803c5a9`, review merge, merged `6a482760`, gate `da66dd17ed3fdf62`)

## What

RC5 decode kernel work. 172 mapped `ds41_attn_sparse_sink_fold` (1.79 ms/step, 43 calls, ~41 µs
each, 8.2 TFLOPS): 8×8 `simdgroup_matrix` attention is **issue-bound** (MMA 21.8 µs = 37 %,
key read 12.1 µs = 20 %, merge 14.9 µs = 25 %; s16 already wave-optimal; MSL has only 8×8
simdgroup matrices). 172's verdict: the real lever is the **matmul2d 16x32x32 tile** used by the
prefill kernel `ds_attn_sparse_sink_nax_lf8_ws` (164's K=32 tile, bit-exact) — but at M=4 that
kernel runs 118 µs kernel-only (16 TGs, **no split-K**), so it needs the decode shape: split-K
over the key range (parts + merge + fold, like the simdgroup decode has).

**Do:** build a split-K matmul2d decode attention path for M=1..4 (the decode verify band; the
simdgroup kernel stays for whatever it wins). Read 172's report + `~/m172/bench172nax.mm` +
`docs/reports/164-prefill-3k.md` / `121-attn-decode-sgmm.md` and the prefill kernel
(`r4d_ds41_attn.metal` `ds_attn_sparse_sink_nax_lf8_ws`, `RADIANCE_ATTN_K32=0` rollback) and
the simdgroup decode kernel (`DS_ATTN_KERNEL(...)` :1533, KC/KW :5144+). Decide the split-K
geometry (e.g. `parts` key-range slices + a merge/fold kernel or fused epilogue), then implement
behind a new rollback env flag (suggest `RADIANCE_ATTN_DEC_K32=0` → simdgroup path).
**Bit-exact or measured-drift-honest**: compare against the simdgroup decode on probe prompts
(token md5 across reps; if drift, state the delta and its source).

## Bar

- Isolated bench first (172's `bench172.mm` frame): the new kernel total (incl. merge/fold)
  **≤ 25 µs** at M=4 (s16 simdgroup 58.5 µs isolated) — i.e. ≥ 2× — else stop and report.
- Engine, quiet `:8020` same-build paired A/B (doc probe 120 tok greedy × 3 fresh reps):
  `attn_sparse_sink_fold` family **≥ 35 % faster**, step **−0.6 ms or more** (target −0.9),
  decode **+1.3 % or more**; tok/step equal; md5 identical across reps (or honest drift);
  4-doc + image smoke; **rec173 kbench fixtures + floors equal base** (MSL math changed).
  If the bar misses but the kernel is bit-exact and faster: report honestly, parent decides.
- Report `docs/reports/173-attn-splitk.md`, Result in task, append ONE MEMORY line (never rewrite
  MEMORY.md), gate PASS on final tip, push fork `night/173-attn-splitk` (own call, askpass,
  no -f). **No merge.** Hard stop 110 min; NO-CHANGE with the measured map is valid.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` UP (main `392cbda4`,
  4 slots) — stop before serving `:8020`, leave DOWN at the end (parent restores). Never touch
  `:8010`. One engine at a time. Build `scripts/mac/mac-build.sh` from the worktree. `:8020`
  from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to
  `build/radiance_home`), poll `/v1/models`, kill by PID. Artifacts `~/m173/`; 172 bench
  `~/m172/bench172.mm`, `bench172nax.mm`, logs. Note 172: a grid-swap ordering experiment in
  the fused simdgroup spin path hung (deadlock) — don't repeat blind.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line (even in a chain); push
  the branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/173-attn-splitk`
  == `rev-parse HEAD`.

## Result

**NO-CHANGE with the measured map; bar missed 2×.** Built a working split-K matmul2d 16x32x32
decode path (`ds_attn_dec_k32` + `ds_attn_dec_k32_merge`, `RADIANCE_ATTN_DEC_K32=0` → sgmm; prototype
diff `~/m173/proto173.diff`). Isolated M=4 bench (`~/m173/bench173.mm`): sgmm s16 57.8 µs, new pair
s10 56.4 µs (kernel 43.3 + merge 14.2), best s20 53.9 µs (6.7 %), M=5 s10 57.9 vs 76.1 µs (24 %) —
**≤25 µs bar missed** (ablation `nodec` = constant keys still 17.7 + 14.2 = 33.2 µs floor; parts
10.5 MB round-trip at s10; lf8 decode-on-read 25.6 µs vs 6.8 µs cached vector load; MMA only 2–7 µs).
Not bit-exact: 4/131072 bf16 diffs rel_l2 2.77e-4 (M=4), 5/163840 2.47e-4 (M=5). Quiet `:8020`
same-build A/B (doc 120 greedy ×3, `out_ab2`): off sgmm step 45.13 ms / 59.80 tok/s / md5
92257d74,53010bc8,93ae9b85; on prototype 45.20 ms (+0.07 ms flat), tok/step 2.79/2.79/2.61 vs
2.67/2.73/2.67 (drift), md5 2/3 changed; step −0.6 ms / decode +1.3 % / attn −35 % all missed.
Reverted → NO-CHANGE (no MSL diff, no rec173 fixture needed, floors equal base by construction).
Smoke (prototype, `DEC_K32=0`): 4 docs coherent + image finish=stop. Report
`docs/reports/173-attn-splitk.md`; artifacts `~/m173/`; `:8020` killed, `:8000` left down, `:8010`
untouched. Gate `511ade27c0148ae6` PASS on final tree; fork `night/173-attn-splitk` pushed; no merge.
