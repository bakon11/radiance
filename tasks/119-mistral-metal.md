# 119 — Mistral 5 Nano (uncensored iq8r-rtn `.rad`) on Radiance Mac: first serve + profile

**Status:** ready · **Size:** L · **Base:** `night/118-metal-2140-decode` (`715e169d` = fork/main) · **Branch:** `night/119-mistral-metal` · **Date:** 2026-12-29

## Why

Bakon wants Mistral 5 Nano running on Radiance Mac. The `.rad` is already on the Mac
(`~/ai/models/mistral-5-nano-uncensored-iq8r-rtn/mistral-5-nano-uncensored-iq8r-rtn.rad`, 55 G, untagged
from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`, iq8r RTN). Mac daily is now on the 2.14 main line
(`715e169d`, `~/ai/src/radiance-mac/build` rebuilt in 118). `arch/mistrallarge5` plugin builds on Metal
(`mistrallarge5.so` in `radiance_home/architectures`), but Metal rows in `libr4d.so` cover only
DeepSeek-V4.1 (`attn_sparse_sink`, `dense`, `ggml*`, `embed…`) — Mistral ops (`gdp_chunk`/`gdp_update`,
`kv_sdsa_index`/`kv_sdsa_core`, `ar_rmsnorm_had_quant_i8g`, `ar_wres_write*`, latent MoE, MTP draft,
vision) have only HIP rows + `libref` CPU reference rows (engine accepts them with
`--debug-accept-reference-kernels`). First serve will be largely CPU (slow) — that is the point: get a
correct run, see the op→ref list and where the time goes, plan the Metal rows (120+).

## What

1. Read the `.rad` README (config for tp2/tp1 AMD given there), `docs/ARCHITECTURES.md` § Mistral
   NemoChonk-Nano (`mistrallarge5` — native params.json/tekken, `rad-convert` origin), `docs/MAC-METAL.md`.
   Write Mac config `deploy/mac/mistral5-nano.yaml` (in this branch; commit): `tp: 1`, `placement: expert_tiered`,
   `host-pool-mib` sized to Mac RAM, `kv-cache-dtype: fp8`, `vision-tower-placement: ram` (if FFmpeg present),
   `embedding-placement: ram`, `max-model-len` sane (e.g. 32768–65536), `max-num-seqs: 1`, `max-num-batched-tokens: 4096`,
   `prefill-span: 4`, `checkpoint-dtype: bf16`, `num-speculative-tokens: 7`, `draft-coupling: on`, `draft-verify: traversal`,
   `draft-window: fixed`, `draft-depth: adaptive`, `draft-depth-stop: 0.90`, `draft-depth-lag: 1`, `draft-depth-load: on`,
   `draft-depth-load-from: 4`, `draft-hybrid: on`, `server.radiance-home:` its build home, `server.port: 8020`.
   Note engine flags seen in 118's log: `--debug-accept-reference-kernels` might be needed (check `build/bin/radiance --help`).
2. **Window** (Mac daily `:8000` STOPPED for the window — Bakon's rule; AMD `:8010` stays UP and untouched):
   boot the `.rad` on `:8020` from `~/ai/src/radiance-mac/build/bin/radiance` (or the 214 build) with the yaml;
   capture startup log (`/tmp/mac119-mistral.log`): arch plugin load, declared-op resolution (which ops go to
   libref/CPU — list them), memory commit, any RAD_E_UNSUPPORTED; if it hangs at weight load, record where.
   Then a chat smoke (short prompts; also try one 2k prompt) → record prefill ms and decode tok/s. If there is a
   profiling switch (docs/reports pattern from 112), capture top-op time shares; else estimate by N tokens time.
   Quality: 3–5 short sanity prompts (instruction following, math, no refusals), no full HE.
3. Restore Mac daily via `cd ~/ai/src/radiance-mac && nohup ./scripts/mac/serve-mac-daily.sh`; verify `:8000` 200 and
   `:8010` 200. Record `.rad` sha256 + size and what the container descriptor says (quant descriptor, vision tower present).
4. **Report what blocks speed**: ordered list of Metal rows to port (gdp first, sdsa, i8-had, wres, MoE, MTP) with
   the measured/estimated share from the run if available.

## Deliverable

`docs/reports/119-mistral-metal.md` (startup log highlights, op→ref list, run numbers, profile, port plan),
Result in task, ONE appended `MEMORY.md` line, push fork `night/119-mistral-metal` (askpass, no -f). Hard stop 120 min.

## Harness

- Mac ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; daily currently pid ~13347 RC8-replaced 2.14 build on `:8000`
  (“ready”, 164.8 GiB). Stop it for the window (kill pid), restore via `serve-mac-daily.sh` + verify.
- Mac `.rad` 55 G at `~/ai/models/mistral-5-nano-uncensored-iq8r-rtn/`; build `~/ai/src/radiance-mac/build` (2.14, night/118 tree, includes mistrallarge5.so).
- Harbor hook: no `git push ... main` literal nor -f on the same command line; push branch by name; fork=GitHub.
- Do NOT run anything on AMD `:8010` other than a health curl. Do not start slice 120+.
