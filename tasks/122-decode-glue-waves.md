# 122 — decode glue folds + projection waves

**Status:** ready
**Size:** S–M · **Base:** `mac/metal` @ `cafdb79e` · **Branch:** `night/122-decode-glue-waves`
**Deadline: report + push by 19:30 CST.**

## What

`docs/plans/decode-halving.md` §4 #4 / §5 draft 5 (TF `fused.metal` / `fold.metal`):
- hc post into the next prenorm (= `fold.prenormPost`);
- `f.normq`;
- `f.kv`;
- join+hc post (already in 120's `down_reduce_combpost` — coordinate, don't duplicate);
- `x3ProjWaveBatch`: same-shape independent projections in ONE dispatch (wq_a+wkv+comp, wo_a's G groups, …).
**Bit-exact**, no battery re-pin. Estimate **−6 to −8 ms/step**.

## How

1. Read the plan (§1, §4 #4, §5 draft 5), `docs/reports/112-decode-stepbench.md` (the launch/glue profile: 78 `mhc_post_collapse_rmsnorm`, 86 swiglu, 43+43 scatter/gather, …), `docs/reports/119-dense-decode-chains.md`, `docs/reports/120-moe-decode-fuse.md` (if landed — 120 is the MoE fuse; don't re-do its joins).
2. Row bench first, then integrate the folds + the wave batch (new kernels or fused dispatch helpers in `libr4d/r4d_ds41_*` + `arch/deepseek41/deepseek41.cpp`); require bit-identical outputs (bit-exact claim in the plan).
3. kbench; paired battery on `:8020`; gate PASS; report `docs/reports/122-decode-glue-waves.md` + Result + MEMORY; push fork `night/122-decode-glue-waves`; **no merge**.

## Acceptance

- Row bench: folds win (or record + drop); bit-exact (diff 0) or explain; paired battery (doc, code): no regression + measured gain; kbench pass counts; no prefill regression; gate PASS; report + Result.

## Constraints

- **Mac is serialised: wait for `/home/don/.hermes/cache/scratch/mac_free_121` (poll 60 s) before any ssh/build/bench**; 120 then 121 own the Mac until their reports; do host-side code work first. When done: `touch /home/don/.hermes/cache/scratch/mac_free_122`.
- ssh `-i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`; `:8020` only, kill after; **`:8000` daily is LIVE** (Radiance Metal, `cafdb79e`, pid 83545) — leave it alone; TF parked; AMD `:8010` untouched; `deploy/mac/mac-daily.yaml` keep `api-key-env` commented.
- Repo root `/home/don/llms/models/research/radiance-mac` (worktree `.worktrees/night/122-decode-glue-waves`).
- Commit as you go. Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/122-decode-glue-waves`; Harbor denies `-f` — delete remote branch then push `-u` if non-ff.
- Gate: `cd <worktree> && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json` (ccache `__FILE__` quirk: rebuild text/quant/recipe test objs with `CCACHE_DISABLE=1`).
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.

## Result

**Result:** the window key's `rmsnorm_rope_roundtrip` + `kv_store` now run as one Metal launch
(`ds_norm_rope_store` / op `rmsnorm_rope_roundtrip_store`, 43/step, all rows) and two GGUF
projection waves ride the existing `gg_g8_m*` kernel: `gemm_nt_ggml2` (q_a + wkv, one M/K/type,
two N — the pair replaces the two `q_a()`/`kv_g()` issues at T 2..6) and `gemm_nt_ggml8` (wo_a's
eight output groups, per-slot a0..a7/b0..b7/y0..y7, issued in `issue_output_groups` at T 2..6),
with `gg_check` relaxed to any weight operand and `r4d_shape_gemm_nt_ggml2/8` operand
descriptions. **Bit-exact**: all six battery prompts' content byte-identical to base. Row bench
(M=6, GPU-only, 5×50): kv chain 0.0097 → 0.0071 ms (1.36×, −0.11 ms/step), 2-way wave 0.0399 →
0.0256 (1.56×, −0.57), 8-way wave 0.1341 → 0.0667 (2.01×, −2.69; its bench readback hit a
`gpuAddress` vs `contents` harness quirk, engine content is the bit-exact evidence). Paired quiet
battery (pairs 5–7 at the tip): per-token decode −0.17..−0.47 ms/token (−1.0..−1.2 %) on all six
prompts (code 2302.2→2275.8, doc 2857.9→2826.0, haiku 953.1→942.4), prefill prompt_ms flat
(150.1→150.0 code, 2484.8→2479.5 doc). Graph 1842→1962 ops (+40 of each new op), 0 unresolved
bands. kbench: 824 checked, 821 passed, the same 3 pre-existing failures as base (rope_table,
sample_penalties ×2). Gate PASS `20873e0297eafd33` on `1bdd9bdc`, the rebased tip on `mac/metal` `9a034c2f` (pre-rebase `2488b015c1b3bf13` on `51743799`; build-host, build-mac, smoke-mac). Measured −1.1 % vs the plan's −6..−8 ms/step estimate: in a saturated step the
removed launches overlap and merging recovers only the queue gaps (120 saw the same). Report
`docs/reports/122-decode-glue-waves.md`; fork `night/122-decode-glue-waves` pushed; no merge.
