# 175 — land the last decode 1 %: fold split-pcn (170 prototype) + 16-head decode TG (172 candidate)

**Status:** ready · **Size:** M · **Base:** `main` @ `c50d6b52` (rc4 + 167..174 + 165b) · **Branch:** `night/175-decode-last1`

## What

RC5 decode goal 70 tok/s. Probe now 44.3 ms / 60.97 tok/s (171 +1.46 %, 174 +1.75 % since
RC4's 67.2 daily). 70 needs ~0.45 ms. Two small levers already prototyped:

1. **Fold split-pcn** — 170: splitting the pcn phase 4/8 slices per row measured
   **0.0326 ms vs 0.0373 ms (−12.6 %)** on `mhc_post_collapse_rmsnorm_fold`, screened `0` drift on
   one random probe (170 report:58,89,91; prototype `~/m170/`). Fold family is 2.13 ms/step
   (77 calls) → −13 % ≈ **−0.27 ms**. Land it in the engine (split-pcn grid), rollback env flag
   (`RADIANCE_FOLD_SPLITPCN=0` → base), rec175 kbench fixtures + floors if MSL changed; verify
   drift on the doc probe (md5 expected identical if it is bit-exact in engine — check; if a few
   ulp drift, state Δ).
2. **16-head decode TG** — 172: decode attention with 16 heads per TG halves key read
   (12→6 µs) and TG setup (5.5→2.8 µs) but halves groups (4 vs 7 waves at 256 TGs): projected
   **~10 %** on `ds41_attn_sparse_sink_fold` (1.79 ms) ≈ **−0.18 ms**. Implement + measure; if
   the ±wave quantisation eats it (<3 %), drop it and say so.
3. (optional, only if 1–2 are quick) the 0.15 ms `ngram_ids` sync — not required.

## Bar

- Quiet `:8020` same-build paired A/B (doc probe 120 tok greedy × 3 fresh reps): step
  **−0.35 ms or more** (target −0.45), decode **+0.8 % or more** (target +1.0 → ~70);
  tok/step equal; md5 identical across reps (or honest drift stated with Δ and coherent smoke);
  4-doc + image smoke; rec175 kbench fixtures + floors equal base if MSL math changed (aim
  bit-exact). Each lever is independent: land whichever clears its own bar, drop the other.
- Report `docs/reports/175-decode-last1.md`, Result in task, append ONE MEMORY line (never
  rewrite MEMORY.md), gate PASS on final tip, push fork `night/175-decode-last1` (own call,
  askpass, no -f). **No merge.** Hard stop 90 min; NO-CHANGE with measured map is valid.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` UP (main `c50d6b52`,
  4 slots) — stop before serving `:8020`, leave DOWN at the end (parent restores). Never touch
  `:8010`. One engine at a time. Build `scripts/mac/mac-build.sh` from the worktree. `:8020`
  from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to
  `build/radiance_home`), poll `/v1/models`, kill by PID. Artifacts `~/m175/`. Prototypes:
  `~/m170/` (fold bench170_proto + variants), `~/m172/bench172.mm` (decode attn bench incl.
  16-head variant). Check for stray spinning bench processes first (`ps aux | grep bench`).
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line (even in a chain); push
  the branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/175-decode-last1`
  == `rev-parse HEAD`.
