# 172 — decode attention tile: `ds41_attn_sparse_sink_fold` (1.79 ms @ ~8 TFLOPS → target ~0.8–1.0 ms)

**Status:** merged · **Size:** M/L · **Base:** `main` @ `de8d22ab` (rc4 + 167/168/168b/169/170/171) · **Branch:** `night/172-attn-tile` (NO-CHANGE map, tip `4cbd6811`, review merge, merged `392cbda4`, gate `861e5b07cc333906`)

## What

RC5 decode kernel work. Daily after 171: probe step ~45.0 ms, 59.95 tok/s (BB-scale ~68).
167 map: `ds41_attn_sparse_sink_fold` is **1.79 ms/step over 43 calls** (~41 µs each, **~8 TFLOPS**
for 0.34 GFLOP/call) — 167's next named decode candidate (b): "attention decode tile ~0.8 ms".
The decode attention is the simdgroup-MMA kernel of slice 121
(`docs/reports/121-attn-decode-sgmm.md`, `libr4d/r4d_ds41_attn.metal` `DS_ATTN_KERNEL(...)` at
:1533, 128/136/99 KC/KW paths near :5144+, grid.y `parts` split per decode row, index_score
:189). It is far below the M5's MMA peak at M small — the tile/threadgroup layout is the suspect.

**Do:** map it first (≤30 min, quiet `:8020`, `RADIANCE_METAL_CBTIME=1` / `--profile-ops`):
what dominates a 41 µs call (key/value decode? KV read? threadgroup count / occupancy? MMA
tile shape? the fold/merge part?), then ONE lever to cut it toward ~0.8–1.0 ms/step, e.g.:
- wider MMA tile / more heads per threadgroup (fewer TGs, better reuse) for the decode band,
- fuse the fold into the same kernel or drop the merge pass,
- fix the grid.y `parts` split if it over-splits at M=1..4,
- or the KV decode path if it is bandwidth-bound at 8 TFLOPS.
Bar: quiet `:8020` same-build paired A/B (doc probe 120 tok greedy × 3 fresh reps):
`attn_sparse_sink_fold` family **≥ 35 % faster** and step **−0.6 ms or more** (target −0.9),
decode **+1.3 % or more**; tok/step equal; md5 identical across reps (or honest drift stated);
4-doc + image smoke; **rec172 kbench fixtures + floors equal base if MSL math changed**
(slice 164's K=32 prefill tile is bit-exact — aim for the same; `RADIANCE_ATTN_K32=0` exists for
that other kernel, give this one its own rollback env flag).
Report `docs/reports/172-attn-tile.md`, Result in task, append ONE MEMORY line (never rewrite
MEMORY.md), gate PASS on final tip, push fork `night/172-attn-tile` (own call, askpass, no -f).
**No merge.** Hard stop 100 min; honest NO-CHANGE with the map is valid.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` UP (main `de8d22ab`,
  4 slots) — stop before serving `:8020`, leave DOWN at the end (parent restores). Never touch
  `:8010`. One engine at a time. Build `scripts/mac/mac-build.sh` from the worktree. `:8020`
  from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to
  `build/radiance_home`), poll `/v1/models`, kill by PID. Artifacts `~/m172/`; 167/171 probe
  scripts and numbers in `~/m167/`, `~/m171/`.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line (even in a chain); push
  the branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/172-attn-tile`
  == `rev-parse HEAD`.

## Result

**NO-CHANGE with the map (valid).** Isolated `ds_attn_dec_sgmm` bench (M5 Ultra, `~/m172/bench172.mm`,
M=4 H=64 D=512 win=128 topk=512 ratio=2 lf8, 20-dispatch medians): fused 58.5 µs at splits=16
(fold on/off equal 58.4 — fold already fused, free); kernel-only 45.4 µs; ablations: MMA 21.8 µs
(37 %), key read+lf8 decode 12.1 µs (20 %), merge parts read 14.9 µs (25 %, 8.4 MB coherent),
softmax/barriers/setup ~11.5 µs. Splits sweep s8/12/16/20/24 fused 72.8/60.0/58.5/59.1/79.9 µs ,
kernel-only 63.6/50.2/45.4/44.2/61.4 µs → **s16 is already wave-optimal**, grid.y not over-split.
Decode is 8x8x8 `simdgroup_matrix` issue-bound (MSL static_assert only 8x8; 16x8/16x16 unavailable);
16-head TG halves key read but halves groups (4 vs 7 waves) → ~10 % projected; prefill matmul2d
`nax_lf8_ws` at M=4 = 118 µs kernel-only (16 TGs, no split-K) → the next lever is a split-K
matmul2d decode tile (new parts/merge/fold), not a tweak. No code/MSL/math change → md5s, kbench
floors, fixtures untouched (no rec172); base row unchanged (171 quiet :8020: 45.0 ms, 59.95 tok/s,
md5 92257d74/53010bc8/93ae9b85). Report `docs/reports/172-attn-tile.md`; artifacts `~/m172/`;
`:8020` not booted, daily `:8000` stopped and left down, `:8010` untouched; no merge.
 Gate **b5779103f10f7b1d PASS** on final tip (ccache __FILE__ trap tests rebuilt CCACHE_DISABLE=1; build-mac 5.1 s, smoke-mac ok).
