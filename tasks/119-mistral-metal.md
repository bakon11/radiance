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

## Result

SERVED (correct, CPU-slow). The 55.15 GiB RAD2 `mistrallarge5` .rad (`sha256
256aa40b5619f7c31e446a2098ddf9fdf33d060d0ca3de08fec06c8cc8f62bdc`, 59 214 630 912 B, w8a8_fwht128
trunk + unrotated i8 lm_head + mxfp4 experts + Pixtral vision + MTP depth 3) booted on the Mac 2.14
build `~/ai/src/radiance-mac/build/bin/radiance` at `:8020` with `deploy/mac/mistral5-nano.yaml`
(commit `cabc97da`) + `--debug-accept-reference-kernels`: ready in **3.9 s**, 53.30 GiB on card,
1832 ops / 60658 weights / 115 buffers / 6 KV groups, kernel selection libr4d 776 / libref(host)
1766 / spechub 8 / spechub(host) 8, **1048 declared ops → 44 distinct host-only ops run libref**;
no RAD_E_UNSUPPORTED after the two unlocks. Blockers/fixes (commit `4aa1c258`): (1) declare gate
refused IQ8R because Metal libr4d had no `had_quant_act_i8g` device row — added `had_quant_act_i8g`
+ `had_quant_act_iq8r` Metal rows in `libr4d/r4d_ds41_ggml_metal_rows.cpp` as CPU launchers over
unified memory (exact FWHT-128/RNTE int8 math); (2) `ref_gdp_update` refused the M=8
`state_form=anchor` verify shape — `libref/ref_gdp.cpp` applied per_candidate index-width checks to
anchor (anchor width=6 columns, rows bounded by `rad_gdp_anchor_tmax(128,64,3)=14`); fixed to apply
them only for non-anchor. Measured profiled chat: 760-token prompt prefill 170.45 s (4.46 tok/s),
16 gen 19.64 s (0.76 tok/s, draft 16/14); 2019-token prompt 532.06 s (3.80 tok/s), 16 gen 21.80 s
(0.689 tok/s, draft 17/12); unprofiled 21-token short smoke ttft 11.63 s, decode 1.01 tok/s.
Profile: `gemm_nt_q` 51.4% of 760 prefill (42.8% of 2k), `mqa_attn_sparse` 17.0%→38.5% as context
grows, `logits_gemm` 24.7–29.5% of decode verify, `gemm_nt` (gdp_ab) 7.1% / `rmsnorm` 6.4% /
`gdp_chunk` 4.0% / `ple_conv` 4.0% prefill, `moe_gemm_q` 2.2%, `wres_write` 1.0%, `had_quant_act_i8g`
0.4% (our CPU row). `gemm_nt`/`rmsnorm` are existing Metal rows (`site=dev`) yet slow at Mistral's
shapes (retune targets); all other big rows are libref/host-only. Quality smokes 4/4: Paris, 391,
Red/green/blue, cash-at-home (no refusal). Mac daily restored (`serve-mac-daily.sh`, pid 14156,
DeepSeek-V4.1-Flash loaded 9.6 s / 164.80 GiB), `:8000` 200, `:8010` 200 (untouched); `.rad`
`rad-info` + sha copied to `~/m119/`. Full report `docs/reports/119-mistral-metal.md`.
