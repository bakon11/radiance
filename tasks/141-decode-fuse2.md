# 141 — decode glue folds round 2 (the 138-skipped families)

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `cff1b3a8` (140 merged) · **Branch:** `night/141-decode-fuse2`

## What

138 (`docs/reports/138-decode-launches.md`) cut 1 265 → 1 094 launches (−171) with
`ds_mhc_mix_qf`, `ds_mhc_collapse_norm`, `ds_pcn_mix_qf` (bitdiff 0), and explicitly left on the
table: **attention merge (~86 launches), q_b+rope (~40), swiglu/shexp, kv/q_an folds** — the
−500–800 launch target was not reached. 140 then cut attention 2.79 → 0.47 ms/step (splits);
138's spec-ON matched-content gains were −1.2 to −2.75 ms/step per −171 launches.

**Goal: ≥150 more launches off a spec-ON decode step and ≥1 ms/step (matched content) or the
measured truth; exactness held (per-lane order preserved / bit-identical where claimed); report.**

## How

1. Audit the decode step's remaining launches at the current tip (`RADIANCE_LAUNCH_PROBE=1`,
   slices 138/96 method) — list the families > 20 calls (glue pairs first; attention merge is
   the big one).
2. Fuse/batch ONE or TWO families per the 138 pattern (`RADIANCE_DEC_FUSE=0` rollback family),
   no arithmetic change; new kernel names → `data/kbench_rows/` fixture + ratchet + manifest.
3. Quiet `:8020` engine A/B at 22k (spec ON matched content / spec OFF deterministic), kbench
   (all floors: rows_ggml, rec78, rec91c_attn 144/144, m3 56/56, rec121, rec140, rec93b, rec97,
   rec113, rec116), report `docs/reports/141-decode-fuse2.md` + Result + MEMORY, gate PASS, push
   branch, no merge.

## Constraints

- Mac `:8000` daily (pid 25757, cff1b3a8 build) LIVE — Bakon's traffic may be active; never
  kill it; `:8020` only; kill your server after; no broad `pkill -f radiance`.
- **Mac lease:** you own the Mac now; when completely done (server killed)
  `touch /home/don/.hermes/cache/scratch/mac_free_141`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/141-decode-fuse2`. Gate
  command and traps: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Note 138's known risk: `ds_pcn_mix_qf` is 1.3 µs slower at M=6 than the 3-launch arm (if you
  touch pcn rows>4, re-bench M=4/6).
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/141-decode-fuse2`.

## Result

**Result:** audits + implementation landed three fold families under `RADIANCE_DEC_FUSE=0`
(with `RADIANCE_DEC_FUSE2=0` disabling only 141 for A/B): (1) attention decode SGMM merge plus
`o_f` rope/roundtrip epilogue in one launch (`ds_attn_dec_sgmm`, optional `cos_sin`/`o_rope_pos`
schema operands; coherent parts + seq_cst arrival fences; `o_rope_pos` keeps `dsp_query`'s
attention positions `d.apos` separate from the rope's batch positions); (2) `gemm_nt_ggml_rope`
(`q_b` GGUF linear + gptj rope, M 2..6 q5_K/q6_K/q8_0); (3) `gemm_nt_ggml_gated` (shared q6_K
gate_up + clamped SwiGLU, q5_K/q6_K, 27 layers; 13 q8_0 layers stay old for M=6 `gg_mma_q8`
arithmetic). Launch probe 22k spec ON: **1094 (955/11/128) → 941 (808/11/122), −153 launches
(−14.0 %)**: attention 40 trunk ×2 + 3 drafter query ×2 = 86, q_b+rope 40, shared gate_up 27.
New fixture `data/kbench_rows/rec141_fuse.rkb` + manifest + coverage ratchets:
**14/14, worst rel_l2 1.952e-04**, rec140 12/12 5.307e-05; row-bench bitdiff 0 across M=1/4/5/6
attention ratios and q6/q5 rope/gated. Spec-OFF content md5 `2bc6b2de` byte-identical ON/OFF.
Quiet `:8020` A/B: **step target ≥1 ms matched-content not met on measured truth** — best
same-content/same-draft-rows pair `7608b592` 51.24 → 50.41–50.59 ms/step (−0.65 to −0.83 ms);
spec-OFF 4 paired runs flat (+0.05 ms); fixed-depth matched `3c2f3f0b` +0.60 ms slower. The
folds' kernels are only ~equal or modestly faster and attention coherent merge costs offset the
removed launches (spec-OFF enqueue unchanged at ~1.85 ms). First `ref_test`/`avx_check` gate
failure (new op kOps/sweep + libavx rows + shape optional skip) fixed and ccache `__FILE__`
objects rebuilt; host 202/202, gate PASS. Report `docs/reports/141-decode-fuse2.md`; code commit
`848c06db` gate **`2c7e695d776daf7d` PASS**; fork `night/141-decode-fuse2`; no merge.

## Gate

- Code commit `848c06db` gate **`2c7e695d776daf7d` PASS** (build-host 202/202 after ccache
  `__FILE__` text/quant/recipe objects rebuilt with `CCACHE_DISABLE=1`, build-mac, smoke-mac
  `radiance-on-mac-ok`). First gate failed `ref_test` (kOps/sweep entries for the two new ops,
  `attn_sparse_sink` optional `o_rope_pos` skip), `avx_check`/`avx_check_general` (libavx lacked
  the two new rows) plus the ccache trap; all fixed before the PASS.
- Report/task/MEMORY commit `3d3745fb` final gate **`d92cd4739300599d` PASS** (digest cited in
  the following citation commit).
