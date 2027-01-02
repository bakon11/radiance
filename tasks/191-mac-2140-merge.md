# 191 — Mac mainline: merge Radiance v2.14.0 line into 189 `mac/metal` (keep 189 kernels)

**Status:** done — merged v2.14.0 line (`night/118-metal-2140-decode` @ `715e169d`) into 189
`mac/metal` (189/184/182/183 Metal kernels kept byte-identical); gate PASS, A/B parity; see Result.
**Size:** L
**Base:** `mac/metal` @ `bae4c810` (189 landed + live on `:8000`, but CMake `VERSION 2.13.0`)
**Merge:** `night/118-metal-2140-decode` (`715e169d`; v2.14.0 merge `b83ae04a` + 116/117 fixes + 118 engine.cpp decode fix; CMake says `2.14.0`)
**Branch:** `night/191-mac-2140-merge`
**Date:** 2027-01-01

## Objective

The Mac daily `:8000` currently reports `"version":"2.13.0"` because it is built from `mac/metal`
(RC8/2.13 line + 182/183/184/189 kernels). The v2.14.0 Mac line was merged/fixed on
`night/116-metal-2140` → `night/117` (NO PROMOTE) → `night/118-metal-2140-decode` (`715e169d`,
decode terminator fix, PROMOTE) but never merged into `mac/metal`; 182–189 then stacked on 2.13.
Merge `night/118-metal-2140-decode` into this branch on top of `mac/metal` @ `bae4c810` so Mac
mainline/daily gets **2.14.0 + all 189 Mac kernels** (mix WV4/`ds_mhc_post_collapse_norm_v`, 184
MoE, 183/182 indexer, 181 4 slots, etc.). Resolve conflicts per 116/117 resolution (29 files
already resolved there; keep both sides; Metal files unchanged by 116, our 2.13 kernel work stays).
Verify merge tree: CMake `project(radiance VERSION 2.14.0)`, `libr4d` Metal/MM changes from 189/184
preserved, no removed `ds_mhc_mix_wv4`/`ds_mhc_post_collapse_norm_v`/184 MoE symbols; `git diff
bae4c810..HEAD -- libr4d/r4d_ds41_attn.metal libr4d/r4d_ds41_attn_metal.mm` is empty except expected
merge; no unrelated regressions.

Gate: build-host (x86/host), build-mac (`MAC_SRC=ai/src/radiance-mac-191`), smoke-mac; recipe
`radiance-mac-191`; ctest if feasible. If merged tree builds, run a paired quiet A/B on `:8021`
against the current 189 build (`~/ai/src/radiance-mac` daily, 4-slot config; daily `:8000` held
down under global lease, both launchd stubs parked, restore after): spec-ON greedy 4 fresh
`cache_n=0` plus spec-OFF text hash if useful; 130k prompt_ms ≤ base +0.5 % (neutral or better),
64k ≤ base +0.5 %; decode 48-token ±1 % (no regression); HE 4/4 and GSM 8/8 hold; hashes recorded.
If any regression, record honestly; version parity still the target (must document). Report
`docs/reports/191-mac-2140-merge.md` + Result + one MEMORY line; gate PASS final tip; push `fork
night/191-mac-2140-merge`; **no merge to mac/metal, no daily swap yet** (parent/review handles).

## How

1. Read `docs/reports/118-metal-2140-decode.md`, `117-metal-2140-e2e.md`, `116-metal-2140.md`
   from branch `night/118-metal-2140-decode` (or worktree if fetched). Inspect conflicts.
2. `git merge --no-edit night/118-metal-2140-decode`; resolve with 116 rules (union both sides,
   keep 2.13 Metal additions; metal files from 2.14 side unchanged); commit merge. Do not touch
   daily shared `~/ai/src/radiance-mac` while building; use snapshot `~/ai/src/radiance-mac-191`.
3. Verify version/symbols in Mac snapshot after gate build; run `build/bin/radiance --help` smoke;
   optionally `strings build/radiance_home/kernels/libr4d.so` has all 189 kernels + env.
4. Paired A/B `:8021` if feasible: copy deploy config to temp, port 8021, home to 191 snapshot;
   build baseline arm from current 189 snapshot or shared (read-only); daily held down only for
   quiet paired window under one-daily-down lease (`night-one-up-guard.sh mac-slot`), launchd
   stubs parked (`local.tfdash`, `local.tensorfold`), restore both + daily and verify listener
   command + `/v1/models` resident + `OK`; AMD `:8010` stays up. If daily downtime too risky, do
   at least one boot + smoke/answer + quality subset; record what was skipped.
5. Write report + task Result + MEMORY; gate PASS final tip; push fork; ls-remote == HEAD; no merge.

## Acceptance

- Branch contains merge commit of `night/118-metal-2140-decode` into 189 `mac/metal`; CMake
  `VERSION 2.14.0`; 189 kernels intact (strings).
- build-host + build-mac + smoke gate PASS final tip; host tests pass if run; evidence digest quoted.
- A/B if run: 130k/64k within +0.5 % of 189 base; decode within ±1 %; HE 4/4 GSM 8/8 hold; all
  numbers + hashes in report. If A/B skipped, state clearly.
- Report + Result + MEMORY; fork branch pushed; daily :8000 restored on 189 (2.13) until parent
  review/merge; AMD :8010 up; no merge by child.

## Harness

- Worktree `/home/don/llms/models/research/radiance-mac/.worktrees/night/191-mac-2140-merge`;
  branch `night/191-mac-2140-merge`; base `mac/metal` `bae4c810`; merge source
  `night/118-metal-2140-decode` `715e169d`. Mac `hlabs@192.168.1.165` key
  `~/.ssh/id_ed25519_mac`. Snapshot dir `~/ai/src/radiance-mac-191` (MAC_SRC); shared
  `~/ai/src/radiance-mac` is live daily 189; do not touch it during build; daily stays up except
  quiet A/B under lease; Mistral `:8020` untouched; AMD daily `:8010` main188 up.
- Recipe `/home/don/llms/research/harbor/workflow/recipes/radiance-mac-191.json` (basename
  radiance-mac-191); gate via `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate
  radiance-mac-191 --repo "$PWD"`; CCACHE dirs; stale .o rebuild lesson (delete texts/quant/recipe
  objects, `CCACHE_DISABLE=1`).
- A/B: `~/ai/CONFIG` copy with port 8021 and `radiance-home` 191 snapshot; daily hold under lease
  (`mkdir /home/don/.hermes/cache/scratch/daily_window.lease` retry 20s; rmdir end); park both
  launchd stubs per 189 report; after restore verify listener PID command + `/v1/models` resident +
  `Reply with exactly: OK`; never both dailies down. Baseline arm current 189 binary.
- Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git -C "$PWD" push
  -u fork night/191-mac-2140-merge`; verify ls-remote; no merge; no personal commits.

## Result

Done — merge commit `f84fb068` (`night/118-metal-2140-decode` @ `715e169d` into 189 `mac/metal`
`bae4c810`) + host fix `7501b72f` on branch `night/191-mac-2140-merge` (base/task commit
`48513113`); **no merge to `mac/metal`, no daily swap**.

- Conflicts: only `MEMORY.md` content conflict at EOF; resolved as union (2.14 116/117/118 lines
  placed before our 182/183/184/189 lines; no markers/drops). 189 files (`libr4d/r4d_ds41_attn.metal`,
  `r4d_ds41_attn_metal.mm`, `r4d_ds41_ggml_i8.metal`, `r4d_ds41_ggml_metal.mm`, `deploy/mac/mac-daily.yaml`,
  `tools/bench182/183/184/189.mm`) blob-identical to `bae4c810`; `CMakeLists.txt` `project(radiance
  VERSION 2.14.0)`.
- Host merge bug: 116's `core/device/host.cpp` resolution dropped upstream's `return RAD_OK;` in
  `h_vmem_swap` (non-Apple path) → 3 fast tests aborted `double free` (`engine_base_refill_test`,
  `device_test`, `paging_fence_test`). Restored the return in `7501b72f`; all 3 green.
- Merge tree verification Mac snapshot `~/ai/src/radiance-mac-191`: bin sha256
  `4afdba6518a017ceffe7a3a3b75152abe10486d999d588ef63ae664f4dcc827e`, `strings` `2.14.0`;
  `libr4d.so` sha256 `732e8d551d23f2dbcd89a7ea20171442977fd86240132f99670afee740ed8ae4` carries
  `ds_mhc_mix_wv4`/`_fin`, `ds_mhc_post_collapse_norm_v`, `ds_mhc_mix_qf`, `ds_pcn_mix_qfs4`,
  `ds_index_score_nax_wide`, `ds_index_score_nax_gather_wide`, `gg_nax_moe_dev_iq2_q128w2`,
  `RADIANCE_MHC_PREFILL`; smoke `radiance-on-mac-ok`.
- Gate `radiance-mac-191` **PASS `27e3294a33023f19`** on code tip `7501b72f` (build-host 220
  tests: 100 % pass, 0 failed, 6 skipped in 24.1 s; build-mac 159.8 s; smoke-mac 0.46 s);
  evidence `2027-01-02T05-10-49-515Z-radiance-mac-191-27e3294a33023f19.json`. Docs-tip re-gate
  digest in final answer.
- Paired quiet `:8021` A/B vs current 189 base (same 4-slot mac-daily config; spec ON greedy,
  fresh `cache_n=0`; `:8000` held under global lease with both launchd stubs parked; AMD `:8010`
  up throughout): 130k 37 830.7 → **37 637.4 ms = −0.511 %** (bar ≤ base +0.5 % MET; md5
  `c35d2b67…` → `b4892c85…`, pre-existing spec-ON boot drift); 64k 17 626.9 → **17 629.7 ms =
  +0.016 %** (MET; md5 `757acf6a…` identical). 48-token decode ×3: 86.20→86.33 (+0.157 %),
  48.03→48.12 (+0.176 %), 85.02→85.08 (+0.077 %) — all ±1 %; all 3 content md5s identical.
  HE **4/4** both, GSM **8/8** both (HE records 4/4 identical; GSM 7/8 preds identical).
- Daily `:8000` restored on 189 shared build (`pid 43461`, binary
  `/Users/hlabs1/ai/src/radiance-mac/build/bin/radiance`, `2.13.0`): `/health` 200, `/v1/models`
  resident, `Reply with exactly: OK` → `OK`, `system_fingerprint radiance-2.13.0`; stubs
  restored; lease released; AMD `:8010` 200.
- Report `docs/reports/191-mac-2140-merge.md`; artifacts `~/m191/` on Mac and
  `/home/don/.hermes/cache/scratch/m191/` on host. Fork `night/191-mac-2140-merge` pushed;
  `ls-remote` == `rev-parse HEAD`.
