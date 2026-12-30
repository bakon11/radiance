# 121 — Mistral 5 Nano uncensored iq8r-rtn benchmark on the AMD box (TP4 baseline for the Mac)

**Status:** ready · **Size:** L · **Base:** `night/120-mistral-metal-rows` (`6214e0d4`) · **Branch:** `night/121-mistral-amd-bench` · **Date:** 2026-12-29

## Why

Bakon: benchmark Mistral 5 Nano on the AMD box (known to work: full HIP rows) to get the baseline the Mac
(Metal, CPU 4.46 tok/s prefill / 0.76 decode) is chasing. Same `.rad` (`mistral-5-nano-uncensored-iq8r-rtn.rad`,
59.2 GB, sha256 `256aa40b…62bdc`) already on the Mac; container README gives tp2/tp1 AMD configs.

## What

1. **Get the `.rad` onto the AMD box**: rsync from the Mac over LAN (`rsync -a -e "ssh -i ~/.ssh/id_ed25519_mac"
   hlabs1@192.168.1.165:/Users/hlabs1/ai/models/mistral-5-nano-uncensored-iq8r-rtn/ ~/llms/models/rad/mistral5/`)
   — models drive has ~66 GiB free, fits (55.15 GiB). Verify sha256 = 256aa40b…62bdc.
2. **Config** in this branch (`deploy/amd/mistral5-nano-tp4.yaml`): from the README tp2 block → `tp: 4`,
   `tp-wire: exact`, `placement: expert_tiered`, `host-pool-mib: 6144`, `kv-cache-dtype: fp8`,
   `vision-tower-placement: ram`, `embedding-placement: ram`, `max-model-len: 262144`, `max-num-seqs: 8`,
   `max-num-batched-tokens: 4096`, `prefill-span: 4`, `prefill-span-min: 0`, `prefill-span-pass: step`,
   `prefill-span-first: on`, `prefill-tail-snapshot: off`, `checkpoint-dtype: bf16`,
   `num-speculative-tokens: 7`, `draft-coupling: on`, `draft-verify: traversal`, `draft-window: fixed`,
   `draft-depth: adaptive`, `draft-depth-stop: 0.90`, `draft-depth-lag: 1`, `draft-depth-load: on`,
   `draft-depth-load-from: 4`, `draft-hybrid: on`; server port 8011; `server.radiance-home` = the daily
   freeze home (has `mistrallarge5.so` + kernels).
3. **Window**: stop the AMD daily (`:8010`, pid 2954414/2954415, freeze
   `ds41-1214-v2140-ced-chunk12k-pool-20261229`) — watchdog tick runs every 2 min and restarts a DOWN
   daily: hold it with `touch /home/don/llms/.cache/daily-hold` (start_arm returns early when present),
   kill the process, verify :8010 down. Check GPU reset state (`/home/don/llms/scripts/vllm/gpu-reset-state check`)
   before booting. **Never both boxes down**: confirm Mac daily `http://192.168.1.165:8000/v1/models` is
   200 before stopping AMD; keep AMD window as short as possible. Boot the Mistral serve on `:8011`
   with the freeze binary (`…/ds41-1214-…/radiance --config deploy/amd/mistral5-nano-tp4.yaml`).
4. **Bench** (same protocol as the Mac numbers; log at `/home/don/.hermes/cache/scratch/mistral-amd/`):
   - quality: HE 164 + GSM 200 full sets (llm_benchmarks venv on this box) → pass@1;
   - prefill: 760-tok and 2019-tok prompts (exact Mac protocol from 119) → prefill tok/s, ttft;
   - decode: 48-token greedy ×3 (code48/prose48/code48b as 117) and 16-token as 119 → decode tok/s;
   - 4-conc TTFT probe (48 reqs) → agg tok/s, TTFT p50/p99;
   - optional 32k/64k prefill if time (Compare to Mac: 119 prefill 4.46/3.80 tok/s, decode 0.76; 117 daily numbers).
5. Restore AMD daily: `rm /home/don/llms/.cache/daily-hold`; `restore-8010.sh` (or
   `serve-ds41.sh`) → :8010 ready; verify `/v1/models` 200 and Mac :8000 200. Stop the :8011 bench.

## Deliverable

`docs/reports/121-mistral-amd-bench.md` (config, numbers vs Mac 119, verdict), Result, ONE appended
`MEMORY.md` line, push fork `night/121-mistral-amd-bench`. Harbor gate if code changed (config only → no).
Hard stop 120 min.

## Harness

- Agent host = AMD box (daily :8010 pid 2954414/2954415; watchdog `/home/don/llms/scripts/vllm/serve-watchdog`,
  hold file `/home/don/llms/.cache/daily-hold`; restore `/home/don/llms/models/research/radiance/ds41-daily/restore-8010.sh`).
- Models drive `/home/don/llms/models` 66 GiB free; put `.rad` in `~/llms/models/rad/mistral5/`.
- Mac ssh key `~/.ssh/id_ed25519_mac` (hlabs1@192.168.1.165); Mac daily :8000 stays UP (120 is using the Mac too — do not stop it).
- Harbor hook: no `git push ... main` literal / -f on same command line; fork=GitHub.

## Result

BENCHMARKED (AMD TP4 baseline; config-only, no engine change). The 55.15 GiB RAD2 `mistrallarge5`
`.rad` (sha `256aa40b…62bdc`, 59 214 630 912 B) served on the AMD box with the daily freeze binary
`ds41-1214-v2140-ced-chunk12k-pool-20261229` (radiance 2.14.0) + `deploy/amd/mistral5-nano-tp4.yaml`
(`a6f88ccd`) at `:8011`: **ready ~8 s** (load 6.8 s), **TP4, no `--debug-accept-reference-kernels`**,
`holding 26.99 GiB a card` (vram_weights 12.82 + vram_kv 12.68), 1996 declared ops / 16114 weights /
177 buffers / 6 KV groups. Measured vs Mac 119 CPU-libref: prefill **11 413 tok/s @760** (4.46 →
2 559×; TTFT 67.0 ms vs 170.45 s) and **15 330 tok/s @2 019** (3.80 → 4 034×); decode **190.9 tok/s**
(16 gen @760, 0.76 → 251×) / **189.3** (@2019, 0.689 → 275×), fresh 48-token mean **265.5 tok/s**
(273.8/247.8/275.1), 16-token 309.5; 4-conc 48-req probe **48/48, 627.7 agg tok/s, client TTFT p50
58.3 / p99 89.7 ms** (server 44.2/76.4), decode p50 186.2; optional **32k 15 593 / 64k 15 481
tok/s** (3 reps, flat). Quality (EXTRA_BODY `reasoning_effort: low`, greedy): **HE 151/164
(0.9207)** at the 117-standard 1024 cap, **156/164 (0.9512)** at 2048 (5 tasks were only
output-truncated at 1024), **GSM 196/200 (0.980)** at 512 = 1024. Window: Mac `:8000` 200
throughout; AMD daily held 17:28:30, stopped; Mistral `:8011` booted 17:29:54.8 → 200 17:30:03;
`:8011` stopped 18:01:07; hold removed; `serve-ds41.sh` READY 25 s (`:8010` 200, pid 3200853),
Mac `:8000` 200. Report `docs/reports/121-mistral-amd-bench.md`; artifacts
`/home/don/.hermes/cache/scratch/mistral-amd/`; branch `night/121-mistral-amd-bench`.
