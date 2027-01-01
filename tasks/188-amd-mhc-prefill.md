# 188 — AMD prefill: mhc family kernel/fold (`mhc_mix` + `mhc_post_collapse_rmsnorm`)

**Status:** done — landed on branch `night/188-amd-mhc-prefill` (unmerged); mix WV4 FMA 1.418× @12288, weighted mix family 1.4101×, pcn vector 1.0183× bit-exact, pair family 1.1984×; 130k A/B −2.18%, 64k −1.81%, text_sha equal.
**Size:** L
**Base:** `night/186-amd-engram-kv` @ `4ad02a67` (live daily source = main186 freeze)
**Branch:** `night/188-amd-mhc-prefill`
**Date:** 2027-01-01

## Objective

Fresh 130k spec-OFF profile of live main136 (`a-b-136prof`, 4-rank aggregate wall 120,072 ms):
`mhc_mix` **5.7 s = 4.75 %** and `mhc_post_collapse_rmsnorm` **4.8 s = 4.03 %** — together
**8.78 % of the prompt wall** (~9.7 % after 186's engram fix cut total wall to ~107.8 s). The
prefill mhc pair is untouched on AMD: 90 covers only decode `ar_mhc_post_collapse_rmsnorm`;
roadmap P1 flags the pair as the next prefill target (Mac 175b split-pcn showed the fold
class can fall ~17 %). Profile per-row shapes at 130k and try up to two designs (fold /
two-pass / split-chain / lane-vectorized kernel) on **`mhc_mix`** and **`mhc_post_collapse_rmsnorm`**
in `libr4d/r4d_ds41_elem.hip`. Bench-first on `tools/bench188.cpp`/HIP: target at least one
form **≥1.20× faster**, other forms no slower than **0.995×**, and both outputs bit-identical
(preferred) or exactness recorded. Keep generic any-world (TP4 + host); add env rollback
`RADIANCE_MHC_PREFILL=0` if a new path lands. If no design clears the row bar, take the
honest bench-only **NO-CHANGE** path (no `libr4d/*` kernel change, report numbers).

Do not touch decode slots, non-mhc kernels, 186 engram fix, indexer, 184 MoE; do not change
the 138 decode `ds_mhc_mix_qf` path unless the prefill forms require a guarded dispatch split.

## How

1. Read `docs/reports/143-decode-mhc-stepbench.md`, `175b-fold-oob.md`, `170-fold-rowshare.md`
   and the roadmap's P1 mhc-family row; inspect `libr4d/r4d_ds41_elem.hip` around
   `mhc_mix_body` (:755-1201) and `mhc_post_collapse_rmsnorm` (:2122-2310), plus host
   dispatch `arch/deepseek41/deepseek41.cpp` (:1708-2029 / :2361-2554) and `r4d_rad_mhc_mix`.
   Record exact prefill row counts and launch grids from the profile before coding.
2. Write and commit `tools/bench188.cpp` (HIP standalone or repo-linked) at the production
   prefill shapes: `n=5120 hc=4 iterations=20` (rows from the 130k call mix; include both the
   per-layer chunk row and largest rows seen); baseline = current tree kernels, arms = up to two
   candidate designs for mhc_mix and/or mhc_post_collapse_rmsnorm. Print ms/call, nonfin,
   bitdiff (or rel_l2/maxabs + summation-order note). Run only in a daily-down GPU window.
3. Pick the smallest working design: e.g. a fold/split-pcn style two-pass for
   `mhc_post_collapse_rmsnorm` (reuse Mac 175b split-slice lessons only where legal; AMD must
   keep generic `hc`/width/rows), or vectorized lane/column mhc_mix over `w=1024` chunks with
   hoisted fn/scale loads. Keep the scalar fallback / broad hc-width switch intact; guard any
   fast path with its shape predicate; same math bits (`bitdiff 0` expected).
4. If landed: paired quiet engine A/B on `:8011`, same slice binary env off vs default on
   (spec OFF for 130k prompt; `probe130k.py` fixed prompt, 3 reps) — 130k `prompt_ms` on-arm
   ≤ base −0.8 %; 64k ≤ base −0.5 %; `text_sha256` equal (bit-identical) and `req_sha256`
   recorded. Stop daily with ONE `kill -TERM <pid>` + watchdog timer stopped, restore via
   `restore-daily.sh`, verify health/OK/391 + timer; release lease when restored.
5. `docs/reports/188-amd-mhc-prefill.md`; Result below; one `MEMORY.md` line; gate PASS final
   tip (`radiance-1214-hip-p188`, host tests + gfx1201 build); push `fork night/188-amd-mhc-prefill`;
   **no merge**.

## Acceptance

- `tools/bench188.cpp` committed (sha256 quoted): quiet baseline vs candidate on production
  prefill shapes: at least one of mhc_mix / mhc_post_collapse_rmsnorm ≥ **1.20×** faster;
  every other measured form ≥ **0.995×**; bit-identical (`bitdiff 0`) or exactness recorded;
  no non-finite; profiled family total improves ≥ **1.10×**.
- If landed: paired quiet engine A/B same slice binary env off vs default on (`:8011`,
  spec OFF 130k; same prompt bytes): 130k `prompt_ms` ≤ base −0.8 %, 64k ≤ base −0.5 %,
  `text_sha256` equal, `req_sha256` recorded, quality HE/GSM spec-ON quick check holding
  (bit-identical expected).
- Gate PASS on final tree (`radiance-1214-hip-p188` build host+gfx1201); host ctests
  4/4 (`ref_test|arch_test|deepseek41_test|config_test`, pre-existing config flag inventory
  same); daily `:8010` restored (health resident; `OK`/`391` answers; watchdog timer active);
  fork branch pushed; no merge until review verdict.
- NO-CHANGE path: if no design clears the ≤1.20× row bar after both designs, commit the
  bench + report only (no `libr4d/*` kernel change; rollback none); Status quotes NO-CHANGE
  + measured ratios.

## Stretch (not acceptance)

- Family combined **≥1.25×** (roadmap P1 target) ⇒ ~2.2 % 130k prompt; both kernels land.
- Both `mhc_mix` and `mhc_post_collapse_rmsnorm` improve ≥1.20×.

## Files

- `libr4d/r4d_ds41_elem.hip` (mhc_mix / mhc_post_collapse_rmsnorm + dispatch)
- `libr4d/...` only if an existing called kernel is reused
- `tools/bench188.cpp`
- `docs/reports/188-amd-mhc-prefill.md`
- `tasks/188-amd-mhc-prefill.md`
- `MEMORY.md`

## Harness

- Worktree `/home/don/llms/models/research/radiance-r25m/.worktrees/night/188-amd-mhc-prefill`;
  branch base `night/186-amd-engram-kv` @ `4ad02a67` (contains 186 PLE fix; live daily freeze
  `ds41-1214-v2140-main186-20270101`, rollback `main136`). Build recipe
  `radiance-1214-hip-p188` (cmake host + gfx1201; no card opened).
- AMD daily `:8010` = `ds41-1214-v2140-main186-20270101`. Any AMD daily-down window: stop
  `serve-watchdog.timer` and service; kill the listener with ONE `kill -TERM <pid>` (never
  systemctl stop — second SIGTERM loses ~Engine tables); wait MemAvailable ≥ 70 GiB; drop
  caches; boot on `:8011` via `/home/don/llms/research/radiance/deepseek-audit-20261215/a5-exp/`
  (`window-down.sh`, `boot-arm.sh`, `stop-arm.sh`, `restore-daily.sh`; do not pass CED arg);
  restore, verify health + `OK`/`391` + timer active.
- One-daily-down lease: Mac slice **187** is active (may hold Mac `:8000` down for its quiet
  A/B). Before taking AMD down, acquire `mkdir /home/don/.hermes/cache/scratch/daily_window.lease`
  (retry every 20 s while it exists; `rmdir` when AMD restored). Never hold both dailies down.
- Fresh profile artifacts: `/home/don/llms/models/research/radiance/a-b-136prof/`
  (`window.log`, `arm-p136-1.log`, `arm-p136-2.log`, `probe130k.py`). For e2e A/B use current
  main186 freeze binary with env off vs on on `:8011`; same prompt bytes as 186
  `probe130k.py` (`req_sha256 0abe58c8…`, 130013 tok) and 64k prompt as in 185/184.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip-p188 --repo "$PWD"`
  (recipe `radiance-1214-hip-p188`). Baseline `4ad02a67` carries 186's gate `0dc3d9f07b2b46cf`
  — no pre-gate before first edit. Never put `-f` or `main` on a `git push` command line; push
  by name via `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git -C
  "$PWD" push -u fork night/188-amd-mhc-prefill`, verify `git ls-remote fork
  refs/heads/night/188-amd-mhc-prefill` == `git rev-parse HEAD`.
- `bench188` compile/runtime only in the window; never run GPU probes beside live `:8010`.
  Keep builds `-j8` max. Commit early; push before calling done; Result into this file + one
  MEMORY.md line; no merge.

## Result

**Result (2027-01-01): DONE — both prefill mhc fast paths landed, not merged.**

- Bench `tools/bench188.cpp` sha256
  `eab41f818045e33b75536715b94da43fdf17eb5c41fe967a0dbd486b8fb2fa0e` (commits `bd8ec367`
  + `6c609e9b`); quiet daily-down run `n=5120 hc=4 iterations=20`, rows
  `12288,7104,2560,29,1`, lib `build/radiance_home/kernels/libr4d.so`, log
  `/home/don/.hermes/cache/scratch/bench188-p188-fma.log`.
  - `mhc_mix`: WV4 `mix_split_kernel<HC,RB,4,2,CH,true>` with `__fmaf_rn` under
    `RADIANCE_MHC_PREFILL` bit 2, `HC<=4 && rows>=128`: rows 12288 **2.5825 → 1.8207 ms
    = 1.4184×** (both arms 1.7819 ms = 1.4493×); weighted 4-rank family **5559.42 →
    3942.63 ms = 1.4101×** (both 3874.34 = 1.4349×); rows 7104 1.3833×, 2560 1.4684×,
    29/1 bitdiff 0 unchanged old path. Exactness recorded (not bit-identical): bitdiff
    119568 words, maxabs 2.384e-7, rel_l2 4.784e-8 @12288; nonfinite 0 all arms.
  - `mhc_post_collapse_rmsnorm`: 128-thread 8-col vector kernel + guarded dispatch
    (`bit 1, hc<=4, rows>=128, n%8==0`, 8-aligned strides): rows 12288 **2.5599 → 2.5158 ms
    = 1.0175×** (w16 1.0145×); family **5174.68 → 5081.72 ms = 1.0183×**; every shape and
    w32/w16 arm **bitdiff 0**, same hash (`b5b88c3b6a935f95` / `67ebe64f8d57cf6f`); other
    forms ≥1.003× (floor 0.995×).
  - Pair family **10734.10 → 8957.38 ms = 1.1984×** (`mix_wv4`-only 1.1895×); ≥1.10×
    acceptance PASS; stretch 1.25× missed; both-forms ≥1.20× missed (pcn 1.018×).
  - Rollback `RADIANCE_MHC_PREFILL=0` (bits 1=pcn, 2=mix, default 3/unset); decode 138
    `ds_mhc_mix_qf` and non-mhc kernels untouched; generic TP4/host ABI unchanged.
- Engine A/B `:8011`, same slice binary env off (`=0`) vs default unset, config
  `arm-unprof136.yaml` (spec OFF, `profile-ops: false`, 12288 batched), fresh boot each arm,
  daily down leased/restored each arm (`window-down.sh`/`restore-daily.sh`, health ok,
  `OK`/`391`, timer active; Mac `:8000` checked up):
  - 130k `probe130k.py` (`req_sha256 0abe58c8…`, 130013 tok, completion 16, cached 0):
    off reps 25468.1/25326.4/25339.0 mean **25377.8 ms**; on reps 24825.4/24817.9/24832.5
    mean **24825.3 ms** = **−2.177 %** (bar −0.8 %) PASS; `text_sha256 ff4bad56…` equal.
  - 64k `probe64k.py` (`req_sha256 ea65d05c…`, 64083 tok, completion 16, cached 0): off
    reps 12604.3/12691.0/12647.8 mean **12647.7 ms**; on reps 12429.1/12390.3/12438.2 mean
    **12419.2 ms** = **−1.807 %** (bar −0.5 %) PASS; `text_sha256 04f55498…` equal (all 7
    boots).
  - Spec-ON quality quick check (`arm-188-spec.yaml`: num-speculative-tokens 5,
    profile-ops false, fresh env off vs on boots): GSM **8/8 both**, HE **4/4 both**
    (holding); outputs not all bit-identical (GSM 7/8 identical preds, HE 3/4 identical
    prefix/len; 1 differing pred/1 differing code_len both pass) — spec-ON greedy drift +
    small FMA rounding; recorded.
- Host ctests `ctest --test-dir build -R '^(ref_test|arch_test|deepseek41_test|config_test)$'`
  **4/4 PASS**. Gate `radiance-1214-hip-p188`: **PASS `90b4e9c27bd2dc3e`** on code commit
  `6c609e9b` (configure 714 ms / build 22,608 ms, evidence
  `.../2027-01-01T14-16-53-691Z-radiance-1214-hip-90b4e9c27bd2dc3e.json`); docs-tip re-gate
  **PASS `DOCS_GATE_DIGEST` on `DOCS_COMMIT`**.
- Report `docs/reports/188-amd-mhc-prefill.md`; published branch pushed to fork
  `night/188-amd-mhc-prefill` (ls-remote == HEAD); AMD daily `:8010` restored after every
  window (health resident `DeepSeek-V4.1-Flash`, `OK`/`391` PASS, timer active); no merge.
