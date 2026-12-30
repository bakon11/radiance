# 121 — Mistral 5 Nano uncensored iq8r-rtn benchmark on the AMD box (TP4 baseline for the Mac)

**Result:** first full serve + benchmark of `mistral-5-nano-uncensored-iq8r-rtn.rad` on the AMD box
(4× R9700): the daily freeze binary `ds41-1214-v2140-ced-chunk12k-pool-20261229` (radiance 2.14.0) +
`deploy/amd/mistral5-nano-tp4.yaml` (commit `a6f88ccd`) serve `:8011` with **TP4 and no reference
kernels**, ready in ~8 s (load 6.8 s), `holding 26.99 GiB a card` (vram_weights 12.82 GiB +
vram_kv 12.68 GiB), 1996 ops / 16114 weights / 177 buffers / 6 KV groups. Measured against the Mac
119 CPU-libref numbers: prefill **11 413 tok/s @760** (4.46 → 2 559×, TTFT 67.0 ms vs 170.45 s) and
**15 330 tok/s @2019** (3.80 → 4 034×, TTFT 132.2 ms vs 532.06 s); decode **190.9 tok/s** for 16 gen
after 760 (0.76 → 251×) and **189.3** after 2019 (0.689 → 275×), fresh 48-token decode mean **265.5
tok/s** (273.8 / 247.8 / 275.1); 4-concurrency TTFT probe (48 req, L4) **48/48**, 627.7 agg tok/s,
client TTFT p50 58.3 ms / p99 89.7 ms; optional **32k 15 593 / 64k 15 481 tok/s**; quality
**HE 151/164 (0.9207)** at the 117-standard 1024 cap and **156/164 (0.9512)** at 2048,
**GSM 196/200 (0.980)** (same at 512 and 1024). AMD daily restored (`serve-ds41.sh` READY 25 s, pid
3200853, `:8010` 200; Mac `:8000` 200 untouched).

## 1. `.rad`, config, window

- `.rad`: `/home/don/llms/models/rad/mistral5/mistral-5-nano-uncensored-iq8r-rtn.rad`,
  **59 214 630 912 B (55.15 GiB)**, sha256
  `256aa40b5619f7c31e446a2098ddf9fdf33d060d0ca3de08fec06c8cc8f62bdc` (checked; matches 119). Copied
  from the Mac by `rsync -a` at 107 MB/s (59.2 GB in ~9 min), same file as the Mac 119 container.
- Config `deploy/amd/mistral5-nano-tp4.yaml` (commit `a6f88ccd`): README tp2 block → `tp: 4`,
  `tp-wire: exact`, `placement: expert_tiered`, `host-pool-mib: 6144`, `kv-cache-dtype: fp8`,
  `vision-tower-placement: ram`, `embedding-placement: ram`, `max-model-len: 262144`,
  `max-num-seqs: 8`, `max-num-batched-tokens: 4096`, `prefill-span: 4` / `-min: 0` / `-pass: step` /
  `-first: on`, `prefill-tail-snapshot: off`, `checkpoint-dtype: bf16`, `num-speculative-tokens: 7`,
  `draft-coupling: on`, `draft-verify: traversal`, `draft-window: fixed`, `draft-depth: adaptive`
  (`-stop: 0.90`, `-lag: 1`, `-load: on`, `-load-from: 4`), `draft-hybrid: on`, `server.port: 8011`,
  `server.radiance-home` = the daily freeze home (`…/ds41-1214-v2140-ced-chunk12k-pool-20261229/home`).
- Binary: the freeze `radiance` (27 467 944 B, radiance 2.14.0) — has `mistrallarge5.so` in its home.
- Window: Mac `http://192.168.1.165:8000/v1/models` 200 before and throughout (never touched);
  `touch /home/don/llms/.cache/daily-hold` at 17:28:30; killed the daily (pids 3181727/3181731,
  the restarted `ds41-1214-v2140-ced-chunk12k-pool-20261229` TP4), `:8010` down 17:28:31; VRAM
  returned to ~60 MB a card; `gpu-reset-state check` rc=1 (clean). Booted 17:29:54.8 → `/health` 200
  at 17:30:03 (~8.2 s wall, log says `loaded … in 6.8 s`). Bench finished; `:8011` stopped
  18:01:07; hold removed; `cd …/ds41-daily && serve-ds41.sh` → `READY 18:01:51 … :8010 in 25s |
  models: DeepSeek-V4.1-Flash`; `:8010` `/health` 200 and `/v1/models` 200 (pid 3200853), Mac
  `:8000` 200. Window 33 min.

## 2. Startup highlights (`/home/don/.hermes/cache/scratch/mistral-amd/serve.log`)

- `STARTUP REPORT -- radiance 2.14.0`; `device: AQL backend, 4 device(s) [0:gfx1201 …]`;
  `model: mistrallarge5 arch=mistrallarge5 quant=w8a8_fwht128 72 layers 1048576 ctx`;
  `vocab 262144 tokens, bos=1 eos=2`; peer-to-peer across the 4 cards; chained launches on.
- `declare: 1996 ops, 16114 weights, 177 buffers, 6 KV groups`. No `RAD_E_UNSUPPORTED`; no
  `--debug-accept-reference-kernels` needed.
- `load: 63898 weights, 55.88 GiB placed from 55.13 GiB of container read`; `loaded on card(s)
  0,1,2,3 in 6.8 s, holding 26.99 GiB a card (paging owner 1)`; `server: listening on
  http://0.0.0.0:8011 (32 threads, up to 128)`.
- Per-card placement: `vram_weights 12.82 GiB` (static 1.27 GiB + experts 11.55 GiB, whole expert
  plane resident), `vram_kv 12.68 GiB`, `unclaimable 4.01 GiB`; `claimable 29.52 GiB`;
  `weights by tier: VRAM 12.72 GiB, host pool 3.58 GiB, disk 0 B (rank 0)`; token embedding
  384 MiB a rank in the pinned host pool (ram), encoder towers 3.11 GiB a rank pinned in host
  memory (ram), drafter's experts in host pool; host pool 4.99 GiB on rank 0 and 1.88 GiB on ranks
  1–3 (`host-pool-mib: 6144`); pinned by this process 12.58 GiB.
- KV: pool backs 100% of the worst case `8 sequences all at 262144 tokens` (2 097 200 tokens);
  `kv_gdp_state` 32 layers 6.00 MiB (16 slots = 96 MiB), `kv_gdp_conv` 32 layers 2.58 MiB (8 slots =
  20.62 MiB), `kv_sdsa_core` 8 layers page 66 KiB (8.25 GiB), `kv_sdsa_index` 9 layers 18.56 KiB
  (2.32 GiB), `mtp.kv_sdsa_core` 1 layer 16 KiB (2.00 GiB); KV fp8, 12.68 GiB a card.
- Kernel selection bands: `libavx (host) 2904, libgeneric 679, libr4d 2683, libref (host) 264,
  spechub 9, spechub (host) 9` (the engine also lists the chosen rows; e.g. `mqa_attn_sparse ->
  mqa_attn_sparse_h256_bf16 / _fp8ds`, `logits_gemm_i8`, `dsa_*`). Host-site: 7 of 1996 declared ops
  have no host kernel and are pinned to device arithmetic (`ar_wres_write`,
  `wres_read_had_quant_i8g_dual`, `moe_scatter_inv`, `moe_gather_inv`, `router_sigmoid_topk_scatter`,
  `rmsnorm_had_quant_i8g`, `add_rmsnorm`).
- Only warning: `WARN cards-differ: voltage offset -100 mV on 0000:c3:00.0 0000:23:00.0; 0 mV on
  0000:f3:00.0 0000:03:00.0` (pre-existing card tuning mismatch; harmless, noted).

## 3. Run numbers

### Prefill (Mac 119 protocol; greedy max_tokens 16; server timings)

Prompt files are the 2 899-char harbor scene extended with model prose and cut to an exact token
boundary (so `prompt_n` is exactly the Mac 119 counts); prompt md5 for reproducibility:
`prompt760.txt` **760 tok / md5 `b6c1bbea49f584a2d757f5d0cc9c26ca`** (3 274 chars),
`prompt2019.txt` **2019 tok / md5 `dd6aacc54e2e3c6c099792dcbb2249c7`** (8 701 chars).

| prompt | prompt_n | prefill ms | prefill tok/s | ttft_ms | Mac 119 tok/s (ttft) | speedup |
|---|---:|---:|---:|---:|---:|---:|
| 760 | 760 | 66.59 | **11 413** | 67.04 | 4.46 (170.45 s, profiled) | **2 559×** |
| 2019 | 2 019 | 131.70 | **15 330** | 132.18 | 3.80 (532.06 s, profiled) | **4 034×** |

Mac 119 numbers are CPU-libref and profiled (`profile-ops` sync cost) so that factor is an
upper-side comparison; AMD numbers are unprofiled and use the full HIP/libr4d rows.

### Decode (`timings.predicted_per_second`, greedy)

| case | prompt_n | gen | predicted_ms | decode tok/s | draft n / accepted | finish |
|---|---:|---:|---:|---:|---:|---:|
| p760 + 16 | 760 | 16 | 78.58 | **190.9** | 21 / 9 | length |
| p2019 + 16 | 2 019 | 16 | 79.25 | **189.3** | 21 / 9 | length |
| code48 | 27 | 48 | 171.68 | **273.8** | 52 / 31 | length |
| prose48 | 29 | 48 | 189.70 | **247.8** | 57 / 29 | length |
| code48b | 27 | 48 | 170.84 | **275.1** | 52 / 31 | length |
| 16-token ("Say hi") | 17 | 16 | 48.46 | **309.5** | 14 / 12 | length |
| 48-token mean | — | — | 177.41 | **265.5** | — | — |

- vs Mac 119 decode: 0.76 tok/s (760 + 16) → 190.9 = **251×**; 0.689 (2019 + 16) → 189.3 = **275×**.
- Context: 117's Mac daily DS41 48-token decode mean was **60.0 tok/s** (RC8 arm; 118 daily
  66.7/48.0/65.2). Mistral AMD fresh-48 mean 265.5 is 4.4× that (different model/shape).
- The Mistral chat template always thinks: even `"Say hi"` at `max_tokens: 32` emits 32 reasoning
  tokens and empty `content` (any `reasoning_effort` value or none behaves the same); `low` is the
  shortest mode (119). So the 16/48-token perf calls emit reasoning only — `content` empty
  (md5 `d41d8cd98f00b204e9800998ecf8427e` for all), `predicted_n` is the counted budget; the
  throughput numbers above are real `predicted_ms` over those tokens.

### Quality — HE 164 / GSM 200 full sets (greedy, `EXTRA_BODY='{"reasoning_effort":"low"}'`)

Commands (from `/home/don/llms/research/llm_benchmarks`, `env -u PYTHONPATH .venv/bin/python`):
`scripts/gen_humaneval_eval.py --host 127.0.0.1 --port 8011 --label … --limit 164 --max-tokens …`;
`scripts/gen_gsm8k_eval.py … --limit 200 --max-tokens …`; outputs under
`/home/don/.hermes/cache/scratch/mistral-amd/`.

| eval | max_tokens | pass | pass@1 | seconds | note |
|---|---:|---:|---:|---:|---|
| HumanEval | 1 024 | 151/164 | **0.9207** | 205.1 | 117-standard protocol flags |
| HumanEval | 2 048 | 156/164 | **0.9512** | 224.0 | full retest at the larger thinking cap |
| GSM8K | 512 | 196/200 | **0.980** | 80.5 | 117-standard protocol flags |
| GSM8K | 1 024 | 196/200 | **0.980** | 82.2 | identical (cap not the limiter) |

- HE 1024 fails (13): `10, 32, 47, 50, 76, 78, 93, 116, 130, 132, 145, 146, 147`. Several are
  output-truncation artifacts, not model errors: the eval's `chat()` falls back to
  `reasoning_content` when `content` is empty, so a reasoning-only cap is parsed as code. Re-running
  the 13 at 2048 flips 5 to pass (`10, 76, 132, 146, 147`), giving the 156/164 row.
- HE 2048 residual fails (8): 6 code-check failures (`32, 50, 78, 93, 116, 130`) + 2 still
  reasoning-only at 2048 (`47, 145`). A 4096 retest of `32, 47, 116, 145` was 0/4 (`47, 145` still
  no final output, `32, 116` still fail the check) — these are model-side, not a cap artifact.
- GSM fails: `12, 93, 119, 147` (12/147 wrong last number, 93 rounds 36.36 vs gold 36, 119 runs
  out of thinking budget at 512 and 1024); 196/200 stable.
- Mac 119 had no full HE/GSM (4 short sanity prompts only: Paris, 391, RGB, cash-at-home all
  correct/no refusal), so this is the Mistral baseline for the Mac; no ±2 gate applies.

### 4-concurrency TTFT probe (BetterBench v1 corpus, 48 requests, L4)

`python3 probe_l8_ttft.py --endpoint http://127.0.0.1:8011/v1 --model mistral-5-nano-uncensored
--corpus-dir /home/don/llms/vendor/betterbench/corpus/v1 --levels 4 --requests 48`
(temp 0.7, top_p 0.95, top_k 20; prompts 44–175 tok, max_tokens 120–900; 19 953 completion tokens;
`cache_n` 0).

| ok | wall s | agg tok/s | client TTFT p50 / p99 ms | server TTFT p50 / p99 ms | prefill p50 ms | queue p50 ms | decode p50 tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48/48 | 31.8 | **627.7** | **58.3 / 89.7** | 44.2 / 76.4 | 30.4 | 14.0 | 186.2 |

Same probe on 117's Mac daily DS41 (context; same corpus, different model): A = RC8 48/48, 212.1 s,
agg 68.2, client TTFT p50 623.9 / p99 2 386.2 ms, per-req decode p50 23.3 tok/s; C = 214 189.4 s,
agg 75.1, TTFT 470.4 / 2 332.0 ms, dec 20.8. No errors/refusals in either of the 48/48 runs.

### Optional 32k / 64k prefill (fresh nonce prompts from `long24k.txt`, greedy 4, 3 reps/depth)

`python3 prefill_32k64k.py http://127.0.0.1:8011 perf_prefill_32k64k.json`; prompt = nonce + rotated
`long24k.txt` at target char count + suffix; prompt md5s in `perf_prefill_32k64k.json`.

| depth | prompt_n (3 reps) | prefill tok/s (3 reps) | mean tok/s | mean prompt_ms |
|---|---|---|---|---:|
| 32k | 31 975 / 32 012 / 31 998 | 15 566 / 15 606 / 15 607 | **15 593** | 2 051.9 |
| 64k | 64 059 / 63 894 / 63 936 | 15 487 / 15 474 / 15 483 | **15 481** | 4 131.6 |

Per-token prefill is flat 32k→64k (−0.7%); no degradation (KV pool sized for 8×262 144). For
comparison 117's Mac daily DS41 32k/64k prefill was 3 412/3 355 tok/s (different model, M5U).

## 4. Verdict

- **Works as configured**: the AMD box serves `mistral-5-nano-uncensored-iq8r-rtn.rad` with TP4
  on 4× R9700 out of the box (config only, no engine change); all ops land on GPU (libr4d) or
  host rows, no `--debug-accept-reference-kernels`, ready ~8 s.
- **Baseline established**: prefill 11.4k–15.3k tok/s at 760/2019 (15.5k flat at 32k/64k); decode
  190–310 tok/s single-stream; 4-conc 627.7 agg tok/s with TTFT p50 58 ms; quality HE 151/164
  standard (156/164 with 2048 thinking budget) and GSM 196/200.
- **Gap the Mac is chasing** (119 CPU-libref, profiled): AMD is **2 559×/4 034×** faster prefill and
  **251×/275×** faster decode — the Mac port plan (120+ Metal rows) is what closes that; AMD is
  the GPU reference for absolute numbers. 117's daily DS41 decode (60 tok/s) and 4-conc (68–75 agg)
  are 4.4× / ~8–9× below the Mistral AMD numbers here (different model; context only).
- Caveats: Mac 119 is profiled CPU; Mistral template always thinks (short caps = no content);
  HE 1024 undercounts 5 tasks vs 2048; GSM stable. `cards-differ` voltage WARN pre-existing.

## 5. Artifacts

`/home/don/.hermes/cache/scratch/mistral-amd/`: `serve.log` (startup), `boot_mistral.sh`,
`bench_perf.py`, `perf.json` / `perf_main.log`, `scene.txt` / `continuation*.txt`,
`prompt760.txt` / `prompt2019.txt`, `probe_l8_ttft.py` + `probe_l4.json` / `probe_l4.log`,
`prefill_32k64k.py` + `perf_prefill_32k64k.json` / `.log`, `he_sanity/`, `he164/`, `he164_2k/`,
`he_retest2k/`, `he_retest4k/`, `gsm200/`, `gsm200_1k/`, `sha256.txt`, `rsync.log`.
