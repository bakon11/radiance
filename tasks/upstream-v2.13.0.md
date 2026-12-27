# upstream-v2.13.0 — sync `mac/metal` onto Radiance 2.13.0

**Status:** merged — review **reject** (diff truncated at 60 KB; doc drift open; battery pair invalid) but merged per Bakon's sync directive (`mac/metal` ff → `043c5cf7`); fence: gate `1dbe203bd9891d72` (fix `e6cbc735`) + `5f58e12089cdf944` (docs `7863e660`) PASS; doc drift + clean paired battery → slice 104
**Size:** XL · **Base:** `mac/metal` @ `4a199c00` · **Branch:** `night/upstream-v2.13.0` (worktree `.worktrees/night/upstream-v2.13.0`, `git merge v2.13.0` stopped on conflicts)

## What

`radiance-metal-sync v2.13.0` created `.worktrees/night/upstream-v2.13.0` from `mac/metal` and the merge
of tag `v2.13.0` (6 release commits: 2.10.0 → 2.13.0, 232 files, +14210/−1788) stopped on **12 conflicts**:

- `arch/common/rad_block_moe_q.h`
- `arch/deepseek41/deepseek41.cpp`
- `core/CMakeLists.txt`
- `core/device/device.h`
- `core/format/checkpoint.cpp`
- `core/runtime/cputail.cpp`
- `core/text/chat.cpp`
- `libr4d/r4d_ggml_wmma.hip`
- `tests/arch_test.cpp`, `tests/checkpoint_test.cpp`, `tests/config_test.cpp`, `tests/deepseek41_test.cpp`

In 2.13.0 the DeepSeek-side changes are: GLP control-vector steering (`hc_project_mean`, `cv_attn`/
`cv_cn`; needs `num-speculative-tokens: 0`), `ds41_vision.h` op fusions (`act_mul`, fused output+add),
`libr3d/r3d_ds41_sparse.hip` scalar sparse path (AMD HIP). 2.10–2.12 carry the bigger arch work
(`arch/mistrallarge5` = NemoChonk, etc.).

## How

1. Resolve the 12 conflicts: **upstream v2.13.0 wins for shared core code**; our side keeps the Metal
   files (`libr4d/r4d_ds41*.metal`, `r4d_ds41_*_metal.mm`, `r4d_plugin.h` Metal bits, `arch/deepseek41`
   Metal hooks) — where both sides touched the same hunk, take upstream and re-apply our hook.
2. After resolving: check upstream interface changes are carried into the Metal code
   (`grep` the Metal files for changed signatures/ops: e.g. `RAD_OP` params, `rad_op`, field renames in
   `core/device/device.h`, `arch/common/rad_block_moe_q.h`).
3. Build on the Mac (`scripts/mac/mac-build.sh`), Mac smoke, gate with ccache:
   `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo $PWD`
   (known ccache `__FILE__` quirk: rebuild the 4 failing objects with `CCACHE_DISABLE=1`).
4. kbench as 103; quiet battery vs the pre-sync `mac/metal` base (`4a199c00`) in the same window.
5. Report: what 2.10–2.13 brought (esp. DeepSeek), the conflict resolutions (one line each), numbers,
   and whether anything in the release changes the Metal line's behaviour.

## Acceptance (floors — all met → merge)

- Merge resolved cleanly; build + gate PASS on the final commit; digest cited.
- kbench as 103: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
  rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30 (+ index 10/10).
- Quiet battery (TF `requests_running` 0 pre/mid/end, `:8020` killed after): six contents deterministic
  (hashes recorded; byte-identical to the 103-tip baseline if achievable — state any drift and why);
  doc/code prefill no regression vs the paired pre-sync base row.
- `docs/reports/upstream-v2.13.0.md` + Result + one `MEMORY.md` line.

## Stretch

- Say whether 2.13's DeepSeek changes (GLP vectors, vision fusions) or any other release change
  affects the Metal path or promises speed.

## Constraints & harness

- TF `:8000` live: never stop/restart; `:8020` only, killed right after; quiet = `tensorfold:requests_running 0`;
  warm held window (post-103 ~149 GiB window if the memory state allows; else state the window used).
- ccache gate note as above. Build `scripts/mac/mac-build.sh`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`.
- No merge. Push `fork night/upstream-v2.13.0`. Result into this file + one `MEMORY.md` line.

## Result

**Done (no merge; fork `night/upstream-v2.13.0` pushed).** Merge commit
**`25ccf5fcef5bae8df6a67f848a6ceadda70ead36`** (`Merge Radiance v2.13.0 into mac/metal`), carry fix
**`e6cbc735f2ba7c1c2eca24b92615925dd195e46b`** (`Carry w_dtype=bf16 through gemm_nt_f32 Metal: skip
f32-weight tile override`). All 12 conflicts resolved; Mac build (`scripts/mac/mac-build.sh`) + smoke
(`radiance-on-mac-ok`) PASS. Gate on the fix commit **`1dbe203bd9891d72` PASS** (33.3 s, build-host +
build-mac + smoke-mac). kbench as 103: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56,
rec91c_attn 144/144, rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30 + index 10/10 (floors met;
worst rec74 2.434e-3).

Battery pair `b7`/`s7` quiet (`qpre=qmid=qpost=0`, `maxq=0`, `:8020` killed) in a held **~321 GiB /
163 GiB elastic** window (warm ~149 GiB not restored; TF `:8000` stopped 21:12:56Z per Bakon
relaxation, supervisor auto-restarted 21:12:59Z PID 65291, so rows ran with TF up; timing comparison
noisy/contended/invalid for perf, slice `s7` doc prefill 6498.5 ms vs base `b7` 3554.4 ms). Five
non-doc contents byte-identical to 103 baseline in both rows (`29x37` 390e9825, `haiku` b9744b10,
`17x23` 78fde286, `hello` a771e398, `code` c2f6cbc4); doc drifts: base `b7` 421/`0dd55b68`, slice `s7`
**393/`1ac81e4f`** (= 103 baseline); previous post-fix slice `quickbat` doc 484/`eb7310`; pre-fix pair
b6 393/`1ac81e4f` vs s6 104/`31d35078` (28 tok early stop). Op-graph facts: trunk changed only by new
`fill n=1 dtype=bf16 value=1` op (`fill_bf16`, shared_one gate) and 3× `gemm_nt_f32 … w_dtype=bf16`
(same provider `gemm_nt_f32_bf16`); other diffs are DSpark fusions (`a_group=32` etc.). `gemm_nt_f32`
Metal fix verified via op-oracle (host agrees; compressor shapes #311). **Doc drift root cause not
isolated — follow-up slice.** Report `docs/reports/upstream-v2.13.0.md`; final docs commit `7863e660` gate
**`5f58e12089cdf944` PASS** (code gate on `e6cbc735`: `1dbe203bd9891d72`).

