# 83 — Turn on DSpark speculative decode on the Mac (the daily's own spec settings)

Size M–L · Base `mac/metal` @ `5918408a` · Branch `night/83-metal-spec-enable`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/83-metal-spec-enable` to `fork`, fill Result + MEMORY.md.

## Why

After slice 82 the Mac serves the daily `.rad` at ~20.3 tok/s (29×37, 49.3 ms) with **no speculative decode**
(`num-speculative-tokens: 0`, `draft-hybrid: off`). TensorFold's 94.8 tok/s solo is spec-on. Spec is the parity step.

## Facts (recon 2026-12-20, verified on the box)

- AMD daily (`~/llms/research/radiance/ds41-daily/ds41-1214-marker-literal-20261218/daily-host.yaml`):
  `num-speculative-tokens: 5`, `spec-ngram: 0`, `draft-hybrid: on`, `draft-expert-placement: host`.
  Comment there: "spec-ngram 12 forced draft_head_off; 0 loads the container's native 5-token DSpark
  block head and draft-hybrid lets prompt lookup fill in on long matches."
- The DSpark head lives **inside the same `.rad`** the Mac already serves (`mtp.*` DSpark stages,
  `dspark.*` meta; the daily names no drafter model file). `ds41-drafter-q8.rad` (~15.7 GB, on the AMD box)
  is NOT what the daily uses — do not copy it unless the code proves it is needed.
- Mac `~/ai/models/radiance-ds41/mac82.yaml`: `kernels: libr4d,libref`,
  `debug-accept-reference-kernels: true`, `num-speculative-tokens: 0`, `spec-ngram: 0`, `draft-hybrid: off`,
  `host-pool-mib: 4096`, `placement: expert_tiered`, `kv-cache-dtype: fp8`, `debug-placement: true`.
  Mac has ~614 GiB free disk.
- DSpark on Metal today: only `dspark_walk_step_f32` is ported to Metal (slice 74;
  `r4d_ds41_attn.metal` ~813, `r4d_ds41_attn_metal.mm` ~846/958, `r4d_rad_dspark_walk_step`).
  The rest of the DSpark propose/verify rows (spechub etc.) are **not** ported (slice-75 note) → they
  fall back to libref CPU. That is fine for a first measurement; then port the hot ones.
- `draft-expert-placement: host` is AMD host-pool specific — check in the Mac source what it does on a
  single-device Mac config; do not copy it blindly. Set only `num-speculative-tokens: 5`, `spec-ngram: 0`,
  `draft-hybrid: on` first; add more only if the code needs it.

## Scope

1. **Config + boot.** On the Mac copy `mac82.yaml` → `mac83.yaml` (keep `kernels: libr4d,libref` and the rest
   as in 82 — do not change debug flags unless required), set the three spec fields above, serve fresh on `:8020`
   (`cache_n` 0). Does it boot with spec on? Record any errors.
2. **Exactness gate on the four prompts.** 29×37, the winter haiku, 17×23, Hello. Spec decode does not
   have to be bit-identical to no-spec (accept/verify is exact by construction if implemented right) — but
   report whether the four answers are the same as slice 82's (`1073`, the 3-line haiku, `**391`, the Hello
   continuation). If they differ, that is a finding: record the diff and diagnose accept path vs draft head.
3. **Bench spec off vs on** (quiet Mac: TensorFold in-flight requests inflate steps to 75–85 ms; discard those
   runs, as slice 82 did). Report tok/s, ms/step, and accepted tokens/step if logs print it. Same prompts,
   `predicted_ms / predicted_n` metric.
4. **Profile with spec on** (`--profile-ops`, `RADIANCE_PROFILE_EVERY=1`): list DSpark rows/host fallbacks
   and their cost (spechub propose/verify, `dspark_walk_step_f32`, draft head, etc.). Name the top 1–2.
5. **Port the hottest 1–2 DSpark rows to Metal** if the change is small and stays exact (same scalar
   sum-order rule; greedy-text proof via the four answers + kbench where a fixture exists). Else record
   them for slice 84 with the profile numbers.
6. Harbor gate PASS (record digest), commit, push branch (not merged), Result + MEMORY.md.

## Serve/bench discipline

- Build via `scripts/mac/mac-build.sh` (sync target `~/ai/src/radiance-mac` — only one rsync target, no
  parallel Mac jobs). SSH: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`.
- Do NOT touch AMD `:8010` or TensorFold `:8000`/LaunchAgent. `:8020` only; stop it when done.
- Add `-DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=OFF -DRAD_WITH_METAL=ON`; `make -j8`.
- Harbor: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json` for the gate.
