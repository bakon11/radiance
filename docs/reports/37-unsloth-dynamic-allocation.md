# 37 — Unsloth dynamic allocation parity for 1214

**Branch:** `night/37-unsloth-dynamic-allocation` (base `night/38-1214-tool-result-replay`)
**Status:** complete — both Unsloth UD GGUF type maps parsed from headers only, the
UD-IQ2_XXS per-layer allocation mapped to a general rad-convert recipe, a separate
291 GiB `.rad` converted on GPU from the official 1214 safetensors, HE/GSM gated,
daily `ds41-1214-uncensored-20261215` restored on `:8010` with the watchdog active,
`CURRENT` unchanged.

## 1. Parsed Unsloth GGUF type maps (HTTP range reads only)

Script: `scripts/gguf_header_types.py` (new, general; no model name or layer count
hard-coded). It reads the GGUF header of every split shard with HTTP `Range`
requests, parses the metadata KV block and each shard's tensor-info table, and
writes a checked JSON (`schema: radiance.gguf-header-types.v1`) containing every
tensor's GGML type/dims/shard, global type counts, per-layer attention /
shared-expert / routed-expert / Engram summaries, validation checks, and the exact
bytes requested per shard.

Commands:

```text
python3 scripts/gguf_header_types.py --repo unsloth/DeepSeek-V4.1-Flash-1214-GGUF \
  --subdir UD-Q2_K_XL --out .../s37/ud-q2_k_xl.types.json
python3 scripts/gguf_header_types.py --repo unsloth/DeepSeek-V4.1-Flash-1214-GGUF \
  --subdir UD-IQ2_XXS --out .../s37/ud-iq2_xxs.types.json
```

Both runs returned `"ok": true`; every check passed:

```text
checks (both quants):
  split_no_covers_0_to_count_minus_1            true
  shard_file_count_matches_split_count          true
  tensor_count_equals_split_tensors_count       true  (1043 tensors)
  no_duplicate_tensor_names                     true
  no_parse_errors                               true
  header_only_no_full_shard_read                true
```

Range-read proof (weight shards are never read in full; shard 1 is the 5.78 MB
metadata-only shard, `n_tensors=0`, which is read in full by design):

| quant | shards | total shard bytes | HTTP requests | bytes read | read fraction | max single request |
|---|---:|---:|---:|---:|---:|---:|
| UD-Q2_K_XL | 7 | 334,793,555,357 | 12 | 6,175,581 (5.89 MiB) | 0.00184% | 2,086,656 B (shard 1 KV block) |
| UD-IQ2_XXS | 6 | 300,475,475,709 | 11 | 6,110,045 (5.83 MiB) | 0.00203% | 2,086,656 B (shard 1 KV block) |

Shard 1 of each quant is the 5,782,365-byte metadata-only shard (`split.no=0`,
`n_tensors=0`; full metadata/tokenizer KV block). Every weight shard header
(305 tensor-info entries in Q2_K_XL shard 2, etc.) was read in a single 65,536-byte
range request (the smallest weight shard is 1.75 GB). The metric/quant metadata
records `general.quantized_by=Unsloth`, `general.quantization_version=2`,
`quantize.imatrix.file=DeepSeek-V4.1-Flash-1214-GGUF/imatrix_unsloth.gguf_file`,
`quantize.imatrix.dataset=unsloth_calibration_DeepSeek-V4.1-Flash-1214.txt`,
`quantize.imatrix.entries_count=590`, `chunks_count=560`; both split
`split.tensors.count=1043`. Neither GGUF carries `mtp.*`/`trunk` layers 40–42 or
DSpark stages (only the 40 trunk `blk.0..39` layers are present).

### Global GGML type counts

| GGML type | UD-Q2_K_XL | UD-IQ2_XXS |
|---|---:|---:|
| bf16 | 27 | 27 |
| f32 | 571 | 571 |
| iq1_s | 0 | 20 |
| iq2_s | 20 | 45 |
| iq2_xs | 4 | 6 |
| iq2_xxs | 29 | 33 |
| iq3_s | 10 | 0 |
| iq3_xxs | 50 | 15 |
| mxfp4 | 7 | 0 |
| q2_K | 0 | 1 |
| q5_K | 1 | 40 |
| q6_K | 107 | 68 |
| q8_0 | 217 | 217 |
| **total** | **1043** | **1043** |

### Per-layer allocation (trunk layers 0–39)

Counts in the attention/shared columns are non-f32 tensors; f32 norms and router
parameters are fp32 in both quants (571 f32 tensors total). `bf16:+N` marks the
bf16 attention-side extras (compressor/indexer): 5 each at layers 2, 8, 14
(compressor gate/kv + indexer attn_k/attn_q_b/proj), 4 at layer 20
(compressor_kv + indexer attn_k/attn_q_b/proj), and 2 each at layers 24, 28, 32,
36 (indexer attn_q_b/proj) — 27 bf16 tensors total.

**UD-IQ2_XXS**

| layers | attention | shared | routed gate/up | routed down | Engram |
|---|---|---|---|---|---:|
| 0 | q8_0 ×5 | q8_0 ×3 | iq1_s | q2_K | — |
| 1 | q8_0 ×5 | q8_0 ×3 | iq1_s | iq2_xs | q6_K ×1 |
| 2 | bf16:+5, q8_0 ×5 | q8_0 ×3 | iq1_s | iq2_xxs | — |
| 3–4 | q8_0 ×5 | q8_0 ×3 | iq1_s | iq2_xxs | — |
| 5–7, 9 | q8_0 ×5 | q8_0 ×3 | iq1_s | iq2_xs | — |
| 8 | bf16:+5, q8_0 ×5 | q8_0 ×3 | iq1_s | iq2_xs | — |
| 10–13, 15–19 | q8_0 ×5 | q8_0 ×3 | iq2_xxs | iq2_s | — |
| 14 | bf16:+5, q8_0 ×5 | q8_0 ×3 | iq2_xxs | iq2_s | q6_K ×1 |
| 20 | bf16:+4, q8_0 ×5 | q8_0 ×3 | iq2_xxs | iq3_xxs | — |
| 21–24 | q8_0 ×5 (+bf16:+2 at 24) | q8_0 ×3 | iq2_xxs | iq3_xxs | — |
| 25–26 | q8_0 ×5 | q8_0 ×3 | iq2_s | iq3_xxs | — |
| 27–34 | q6_K ×5 (+bf16:+2 at 28, 32) | q5_K ×3 | iq2_s | iq3_xxs | — |
| 35–39 | q6_K ×5 (+bf16:+2 at 36) | q5_K ×3 | iq2_s | iq2_s | — |

Non-layer weights: `token_embd.weight` q8_0, `output.weight` q6_K,
`per_layer_token_embd.weight` q5_K, `output_norm.weight` f32.

**UD-Q2_K_XL**

| layers | attention | shared | routed gate/up | routed down | Engram |
|---|---|---|---|---|---:|
| 0 | q8_0 ×5 | q8_0 ×3 | iq2_xs | mxfp4 | — |
| 1 | q8_0 ×5 | q8_0 ×3 | iq2_xs | mxfp4 | q6_K ×1 |
| 2 | bf16:+5, q8_0 ×5 | q8_0 ×3 | iq2_xxs | iq2_xxs | — |
| 3–4 | q8_0 ×5 | q8_0 ×3 | iq2_xxs | iq2_xxs | — |
| 5–7, 9–13 | q8_0 ×5 | q8_0 ×3 | iq2_xxs | iq3_xxs | — |
| 8 | bf16:+5, q8_0 ×5 | q8_0 ×3 | iq2_xxs | iq3_xxs | — |
| 14 | bf16:+5, q8_0 ×5 | q8_0 ×3 | iq2_xxs | iq3_xxs | q6_K ×1 |
| 15–19 | q8_0 ×5 | q8_0 ×3 | iq2_s | mxfp4 | — |
| 20 | bf16:+4, q8_0 ×5 | q8_0 ×3 | iq2_s | iq3_s | — |
| 21–24 | q8_0 ×5 (+bf16:+2 at 24) | q8_0 ×3 | iq2_s | iq3_s | — |
| 25–26 | q8_0 ×5 | q8_0 ×3 | iq3_xxs | iq3_s | — |
| 27–29 | q6_K ×5 (+bf16:+2 at 28) | q6_K ×3 | iq3_xxs | iq3_s | — |
| 30–39 | q6_K ×5 (+bf16:+2 at 32, 36) | q6_K ×3 | iq3_xxs | iq3_xxs | — |

Non-layer weights: `token_embd.weight` q8_0, `output.weight` q6_K,
`per_layer_token_embd.weight` q5_K, `output_norm.weight` f32.

## 2. Type support, fallbacks and recipe diff

The generated recipe is committed at
`data/recipes/ds41-1214-unsloth-ud-iq2xxs.recipe` (sha256
`51137c26642f29be570131619e90c35ba8b2251b0aa336e9236f22b1a6dbef89`, 1326
rules), generated generally by `scripts/unsloth_recipe.py` (sha256
`f3971702562e227ff4d3fc1c13d9eb753f7ed09780c3c513594bc447a9cf740f`) from the
UD-IQ2_XXS JSON; UD-Q2_K_XL was mapped with the same script
(`.../s37/ds41-1214-unsloth-ud-q2_k_xl.recipe`, scratch).

**No recipe-parser extension was required.** `rad-convert`'s recipe already
expresses a per-tensor/per-layer dynamic allocation (`PATTERN QUANTISER
key=value…`, first match wins, `ffn_*_exps.*.weight` for all experts of a layer,
and per-layer/per-projection rules otherwise). The mapped recipe uses only
existing `ggml type=<T>` and `cast dtype=<T>` rules and is model-general.

### Unsloth types vs Radiance support

Radiance's libquant `ggml` quantiser can write: `q4_0 q4_1 q5_0 q5_1 q8_0 q2_K
q3_K q4_K q5_K q6_K iq4_nl iq4_xs iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq1_s
iq1_m`. However Radiance's GGUF-block serving kernels (`r4d_ds41_ggml` and its
shape table `ds41_ggml_block`) read only **seven** GGML block types (plus F32):
`q8_0`, `q5_K`, `q6_K`, `iq4_nl`, `iq2_xxs`, `iq1_s`, `iq3_xxs`. The Engram
per-layer token table (`per_layer_token_embd.weight`) is read in place only as
bf16 or single-level affine (`q8_0`, `q4_0`, `iq4_nl` + optional codebook).

Directly supported (no mapping) for the trunk: `q8_0`, `q6_K`, `q5_K`, `iq3_xxs`,
`iq2_xxs`, `iq1_s`, plus float `f32`/`bf16` via `cast`.

Unsupported / needing mapping:

| Unsloth GGML type | nominal bits/w | Radiance status | fallback used | nominal bits/w |
|---|---:|---|---|---:|
| `iq2_xs` | 2.3125 | libquant writes; no GGUF-block kernel | `ggml type=iq2_xxs` | 2.0625 |
| `iq2_s` | 2.5625 | libquant writes; no GGUF-block kernel | `ggml type=iq3_xxs` (nearest tie, upward) | 3.0625 |
| `q2_K` | 2.625 | libquant writes; no GGUF-block kernel | `ggml type=iq3_xxs` | 3.0625 |
| `iq3_s` (Q2_K_XL only) | 3.4375 | libquant writes; no GGUF-block kernel | `ggml type=iq3_xxs` | 3.0625 |
| `mxfp4` (Q2_K_XL only) | 4.25 | not in libquant `ggml`; trunk MoeQ refuses retired MXFP4 | `ggml type=iq4_nl` | 4.5 |
| `q5_K` on `per_layer_token_embd.weight` | 5.5 | Engram reader is single-level affine only | `ggml type=iq4_nl` | 4.5 |

`iq2_s`→`iq3_xxs` and `q2_K`→`iq3_xxs` preserve the higher-rate layers rather
than collapsing them to `iq2_xxs`; `mxfp4`→`iq4_nl` is the closest supported
bit rate (4.5 vs 4.25 bits/weight). The Engram table fallback keeps the existing
1017/1214 container's `iq4_nl` table.

### Recipe diff vs `native/ds41-iq2xxs-iq3xxs36-39.recipe`

Base recipe sha256 `394ef47bbebf9fe4c6c5f409c58f01004b115d7fa6761935748767ab35ffc2bb`
(1286 rules). New recipe: 1326 rules — **+40 added** (explicit
`blk.N.glm_router.correction_vl  cast  dtype=f32` for all 40 trunk layers),
**583 changed**, **703 unchanged**, **0 removed**. The 86 rules for stages absent
from the Unsloth GGUF (`blk.40–42` MTP attention/shared/router casts and
`dspark.*` casts; their MXFP4 experts stay unmatched/kept as in 33b) are copied
unchanged.

Trunk allocation change by category:

| category | old `ds41-iq2xxs-iq3xxs36-39.recipe` | new UD-IQ2_XXS recipe |
|---|---|---|
| attention weights (q8_0/q6_K/q5_K) | layers 0–26 q6_K; 27–39 q5_K | layers 0–26 q8_0; 27–39 q6_K |
| shared experts | 0–13 q6_K; 14–26 q8_0; 27–39 q6_K | 0–26 q8_0; 27–39 q5_K |
| routed gate/up | 0–35 iq2_xxs; 36–39 iq3_xxs | 0–9 iq1_s; 10–24 iq2_xxs; 25–39 iq3_xxs* |
| routed down | 0–35 iq2_xxs; 36–39 iq3_xxs | 0 iq3_xxs*; 1–9 iq2_xxs; 10–39 iq3_xxs* |
| `token_embd.weight` | q6_K | q8_0 |
| `per_layer_token_embd.weight` | iq4_nl | iq4_nl (Unsloth q5_K fallback) |
| `output.weight` | q6_K | q6_K |
| Engram `blk.{1,14}.engram_kv` | q6_K | q6_K |

`*` includes mapped unsupported types: layer 0 down q2_K→iq3_xxs; layers 1, 5–9
down iq2_xs→iq2_xxs; layers 10–19 and 35–39 down iq2_s→iq3_xxs; layers 25–39
gate/up iq2_s→iq3_xxs.

Representative diff (`diff -u` of the two recipe files; first-match rules):

```diff
-blk.0.attn_kv.weight  ggml  type=q6_K
+blk.0.attn_kv.weight  ggml  type=q8_0
-blk.0.ffn_down_exps.*.weight  ggml  type=iq2_xxs
+blk.0.ffn_down_exps.*.weight  ggml  type=iq3_xxs
-blk.0.ffn_gate_up_exps.*.weight  ggml  type=iq2_xxs
+blk.0.ffn_gate_up_exps.*.weight  ggml  type=iq1_s
+blk.0.glm_router.correction_vl  cast  dtype=f32
```

(The hand-written example above is illustrative of the four change kinds; the
oracle diff is `diff -u /home/don/llms/research/radiance/deepseek-v41/native/ds41-iq2xxs-iq3xxs36-39.recipe data/recipes/ds41-1214-unsloth-ud-iq2xxs.recipe`.)

## 3. Conversion

Plan-only on the official 1214 source (same inputs/paths as slice 33b):

```text
rad-convert: recipe 1326 rule(s)
I plan  33010 weight(s): 31966 quantised by the recipe, 1044 kept as the checkpoint
        holds them
I plan  experts by rate: 384 ggml in 40 layer(s), 128 kept in 3 layer(s)
I --plan-only: about 290.68 GiB would be written; nothing was written
```

Exact GPU conversion command (tmux session `s37convert`, worktree build, daily
and watchdog stopped first; daily drained SIGTERM in 1 s):

```bash
cd /home/don/llms/research/radiance-r25m/.worktrees/night/37-unsloth-dynamic-allocation
build/bin/rad-convert \
  /home/don/.hermes/profiles/harbor-abl/cache/scratch/1214-src-padded \
  --home build/radiance_home \
  --add /home/don/.hermes/profiles/harbor-abl/cache/scratch/1214-engram-tables.safetensors \
  --recipe /home/don/llms/research/radiance-r25m/.worktrees/night/37-unsloth-dynamic-allocation/data/recipes/ds41-1214-unsloth-ud-iq2xxs.recipe \
  --imatrix /home/don/llms/research/radiance/deepseek-v41/native/ds41-imatrix-native.gguf \
  --sources /home/don/.hermes/profiles/harbor-abl/cache/scratch/s37/ud-iq2xxs-sources.jsonl \
  --arch deepseek41 \
  --gpus 0,1,2,3 \
  -o /home/don/llms/models-rad/deepseek/iq2/ds41-1214-ud-iq2xxs.rad.part
```

Run: `START 2026-12-15 05:13:46 CST`, `END 2026-12-15 06:31:55 CST`, exit **0**;
all four cards via `--gpus 0,1,2,3` (AQL backend 4 devices, no CPU fallback);
33,010 weights written in 4,683 s, 129,280 vocab tokens, journal unlinked on
seal; `.part` renamed to `.rad`.

Why a new path outside `/home/don/llms/models`: that mount (nvme0) was at 99%
with only **20 GiB** free; `/home` (nvme1) has 415 GiB free, so the separate
container lives at `/home/don/llms/models-rad/...`. Stock/uncensored containers
were never written.

Output:

- Path: `/home/don/llms/models-rad/deepseek/iq2/ds41-1214-ud-iq2xxs.rad`
- Size: **312,218,279,936 bytes** (290.78 GiB; `ls -lh` 291G; rad-info reports 290.78 GiB)
- SHA256: `72fb9b8449a409e9605dc1249d3b0c1d3a5069637243e889361481c3a812e59b`

`rad-info`:

```text
format        RAD2, 290.78 GiB, little-endian
architecture  deepseek41
recipe        1326 line(s)
metadata       163 entries
directory      33010 entries
planes         184341
vocab          129280 tokens, 127741 merges, chat template 17076 bytes
data           290.76 GiB, 33010 entries
n_layers 40, n_embd 5120, n_vocab 129280, n_expert 384, n_expert_used 6
```

(`rad-info -v` exit 0: 218,298 lines, 19,273,674 bytes; weight directory 33,010
entries, 40 layers + 3 MTP stages, vision tower and drafter embedded; no
`--components` option in this build.)

### Exact byte / bpw change vs stock 1214

Logical parameter count from the source map: **763,205,402,938**.

| metric | stock 1214 `.rad` | UD-IQ2_XXS dynamic `.rad` | delta |
|---|---:|---:|---:|
| file bytes | 284,954,742,784 | 312,218,279,936 | **+27,263,537,152 B (+25.39 GiB)** |
| data section | 265.37 GiB | 290.76 GiB | +25.39 GiB |
| file bits/param | 2.98693 | 3.27271 | **+0.28578 bits/param** |
| data bits/param | 2.98677 | 3.27255 | +0.28578 bits/param |

Stock 1214 baseline file: `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad`
(sha256 `a1484898bda1c6a609ef288377922fdf9fdaf729fd904264de2537a93e2aae55`,
284,954,742,784 B, stat unchanged). Uncensored 1214 file:
`...-atomic-uncensored.rad` (sha256 `35b1b467734a81ac95ddd6e10c122d813f90dd6b88af2feabfaeaeed4d7480dc`,
284,954,742,784 B, stat unchanged).

## 4. HE / GSM8K gates and delta vs stock 1214

Same harness as slice 34 (`/home/don/llms/research/llm_benchmarks` venv, greedy,
temperature 0), spare boot on `:8011` from worktree build
`build/bin/radiance` (sha256 `4cbce176f0a395691ad3882d5dac8e70997bf450a00d919c8318b4dd456a4d5c`)
with a copy of the daily YAML (port 8011, model = new `.rad`, 1214 template
17,134 bytes `[1214 contract]`; boot 121.2 s, `ready`, text smoke
`37-UD-IQ2XXS` PASS).

```text
$ env -u PYTHONPATH .venv/bin/python scripts/gen_humaneval_eval.py --port 8011 \
    --label ds41-1214-ud-iq2xxs --limit 164 --max-tokens 1024 --out-dir .../s37/he
{"label":"ds41-1214-ud-iq2xxs","model":"DeepSeek-V4.1-Flash","n":164,
 "passed":161,"pass_at_1":0.9817073170731707,"seconds":392.80491852760315,
 "max_tokens":1024,"extra_body":{}}

$ env -u PYTHONPATH .venv/bin/python scripts/gen_gsm8k_eval.py --port 8011 \
    --label ds41-1214-ud-iq2xxs --limit 200 --max-tokens 512 --out-dir .../s37/gsm
{"label":"ds41-1214-ud-iq2xxs","task":"gsm8k","model":"DeepSeek-V4.1-Flash","n":200,
 "passed":194,"acc":0.97,"seconds":694.6127517223358,"extra_body":{}}
```

| gate | UD-IQ2_XXS dynamic | stock 1214 (slice 34) | uncensored daily (slices 35/36) | Δ vs stock | Δ vs uncensored |
|---|---:|---:|---:|---:|---:|
| HumanEval (164) | **161/164** (0.9817) | 155/164 (0.9451) | 156/164 (0.9512) | **+6 (+3.66 pp)** | +5 (+3.05 pp) |
| GSM8K (200) | **194/200** (0.9700) | 196/200 (0.9800) | 196/200 (0.9800) | **−2 (−1.00 pp)** | −2 (−1.00 pp) |

HE improved by +6 over stock 1214 (+5 over the current uncensored daily); GSM
is −2, at the lower bound of the ±2 gate bar (194..198). The container is a
**future daily candidate** on that measurement; `CURRENT` was not changed and no
promotion was performed. (The GSM harness took 694.6 s vs 471 s in slice 35 and
HE 392.8 s vs 247.6 s, reflecting more host/disk-tier expert weights on this
allocation; a first foreground GSM run hit the 600 s command timeout at item
165 with no summary and was rerun to completion.)

## 5. Daily restore and close

```text
$ systemctl --user stop s37-arm-ud          # spare :8011 stopped, no radiance, kfd open 0
$ timeout 280 bash /home/don/llms/research/radiance/restore-radiance
READY 07:09:47 radiance-daily-ds41-tp4 :8010 in 25s | models: DeepSeek-V4.1-Flash
answer check attempt 1/1: q1 OK, q2 391, pass true
daily :8010 up in 31s (host freeze .../ds41-1214-uncensored-20261215); answers PASS; mes=2
RESTORE_RC=0
$ systemctl --user start serve-watchdog.timer
TIMER=active ENABLED=enabled
CURRENT=/home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-20261215
$ curl -sf http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
$ curl -s http://127.0.0.1:8010/v1/models
model DeepSeek-V4.1-Flash resident /home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad
$ /home/don/llms/scripts/vllm/serve-watchdog status | head -1
daily=radiance fallback=radiance fails=0 deep=0/0 :8010=UP serving= reset=clean
```

Watchdog timer ticked after restore (`last` 07:16:20 CST, next 07:18:20) with
`:8010` healthy and `CURRENT` unchanged. Stock and uncensored container sha256s
and stat (size/mtime/inode) are byte-for-byte identical to before the slice;
`CURRENT` symlink target and stat unchanged. No `CURRENT` change, no promotion.

## Artifacts

- Repo: `scripts/gguf_header_types.py`, `scripts/unsloth_recipe.py`,
  `data/recipes/ds41-1214-unsloth-ud-iq2xxs.recipe`, this report.
- Parsed maps: `~/.hermes/profiles/harbor-abl/cache/scratch/s37/ud-q2_k_xl.types.json`
  (sha256 `2fbf9a823cba680d666e52b3725557e47bb8be29739bb40299b08aceae7b35a1`) and
  `.../ud-iq2_xxs.types.json` (sha256
  `c9b6493400073ce5bfca7140786f0d60c0798877ab3d06da6d0c4942c4b7ec75`); Q2_K_XL
  mapped recipe `.../ds41-1214-unsloth-ud-q2_k_xl.recipe`.
- New `.rad`: `/home/don/llms/models-rad/deepseek/iq2/ds41-1214-ud-iq2xxs.rad`
  (312,218,279,936 B, sha256 `72fb9b8449a409e9605dc1249d3b0c1d3a5069637243e889361481c3a812e59b`).
- Conversion log/plan/sources/rad-info/HE/GSM: `.../s37/{convert.log,convert.exit,plan-only.err,ud-iq2xxs-sources.jsonl,rad-info-summary.out,rad-info-v.txt,he/,gsm/,restore.out}`.
- Hashes of binaries/inputs in `.../s37/{hashes-before.txt,shas-final.txt,input-shas.txt,new-rad.sha256,existing-rads.sha256}`.
- `rad-convert` sha256 `d6dfd5d1e45196b3a15a06b16dec8ec916beca2dbab520df84442753e2188723`;
  `rad-info` sha256 `2aeed050dfb0791c058ee5a1e2fc4ce5df80a27945917c76226ad47c7076bc06`;
  `1214-engram-tables.safetensors` `de868205...`; `ds41-imatrix-native.gguf`
  `d2b19814...`; inputs all as slice 33b.
