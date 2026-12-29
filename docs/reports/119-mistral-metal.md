# 119 — Mistral 5 Nano uncensored iq8r-rtn first serve on Radiance Mac (Metal + libref CPU)

**Status:** SERVED (correct, CPU-slow) · Port plan measured · **Base:** `night/118-metal-2140-decode` (`715e169d`)
**Branch:** `night/119-mistral-metal` · **Config commit:** `cabc97da` · **Unlock commit:** `4aa1c258`

**Result:** the 55.15 GiB `mistral-5-nano-uncensored-iq8r-rtn.rad` now serves on the Mac build
(`~/ai/src/radiance-mac/build`, `radiance 2.14.0`, `mistrallarge5.so` present) at `:8020` with
`--debug-accept-reference-kernels` and the yaml below. It is CPU-slow as expected (prefill 4.46 tok/s,
decode 0.76 tok/s at 760 prompt / 16 gen on the profiled arm; 3.80 tok/s prefill at 2019 tokens)
because **the three largest missing generic families (`gemm_nt_q`, `mqa_attn_sparse`,
`logits_gemm`) plus the Mistral GDP / wres / MoE / i8-act ops resolve to libref CPU**, while the
existing Metal `rmsnorm` / `gemm_nt` rows are still slow at Mistral's prefill shapes. Quality sanity
(4 prompts) is correct, the server answers, and the Mac daily was restored (`:8000` 200, `:8010`
untouched 200). Two blockers were fixed to get the first serve (below); both are small and
reversible.

## 1. Config and window

`deploy/mac/mistral5-nano.yaml` (commit `cabc97da`): `tp: 1`, `placement: expert_tiered`,
`host-pool-mib: 32768` (Mac 512 GiB unified; pool + VRAM share one ledger), `kv-cache-dtype: fp8`,
`vision-tower-placement: ram`, `embedding-placement: ram`, `max-model-len: 65536`,
`max-num-seqs: 1`, `max-num-batched-tokens: 4096`, `prefill-span: 4`, `prefill-span-min: 0`,
`prefill-span-pass: step`, `prefill-span-first: on`, `prefill-tail-snapshot: off`,
`checkpoint-dtype: bf16`, `num-speculative-tokens: 7`, `draft-coupling: on`,
`draft-verify: traversal`, `draft-window: fixed`, `draft-depth: adaptive`, `draft-depth-stop: 0.90`,
`draft-depth-lag: 1`, `draft-depth-load: on`, `draft-depth-load-from: 4`, `draft-hybrid: on`;
`server.host: 0.0.0.0`, `server.port: 8020`, `server.radiance-home:
/Users/hlabs1/ai/src/radiance-mac/build/radiance_home`, `server.kernels: libr4d,libref,spechub`,
`server.debug-accept-reference-kernels: true`. Adapted from the container README's tp2/tp1 AMD blocks.

Window: Mac daily (`:8000`, pid 13347) stopped for the window; AMD `:8010` only curled (200).
Restored daily with `cd ~/ai/src/radiance-mac && nohup ./scripts/mac/serve-mac-daily.sh` (pid 14156,
`DeepSeek-V4.1-Flash loaded 9.6 s / 164.80 GiB`, `:8000` HTTP 200 LAN + loopback); AMD `:8010` 200.

Logs / probes: `/tmp/mac119-mistral.log` (unprofiled serve: startup + short smoke), copied to the
Mac's `~/m119/` along with `/tmp/mac119-mistral-prof.log`, `mac119-rad-info.txt`, the sha256 file.

### `.rad` descriptor (`rad-info`, 2026-12-29)

- file: `~/ai/models/mistral-5-nano-uncensored-iq8r-rtn/mistral-5-nano-uncensored-iq8r-rtn.rad`,
  **59 214 630 912 bytes (55.15 GiB)**, **sha256
  `256aa40b5619f7c31e446a2098ddf9fdf33d060d0ca3de08fec06c8cc8f62bdc`**; format **RAD2**,
  little-endian, architecture/model **`mistrallarge5`**, source quant **`w8a8_fwht128`**, 21-line
  recipe, created by `rad-convert` Dec 20 2026 from `mistralai/NemoChonk-Nano-95B-A7B-Uncensored`
  (README: `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`; HF: `StillDeadcode/mistral-5-nano-iq8r-rtn`).
- shape: 72 layers, embd 3072, 16 heads (1 KV head), head_dim 256, ffn 12288, vocab 262144, train
  ctx 1 048 576; 512 experts / top-10 + 1 shared, expert hidden 4096, latent 768,
  `routed_scale 3.16`, `renorm_strategy NORMALIZED_SIGMOID`, `experts_fake_quant mxfp4`,
  `ffn_type squared_relu` (tanh-clamp scale 16); expert layer pattern
  `M-M-M*EMEMEM*EMEMEMEM*...` (hybrid GDP/SDSA/MoE; `layer_naming_convention megatron`).
- SDSA (`dsa.*`): topk 2048, 4 heads, head_dim 128, `fp8_indexer 1`, `fp8_kv_cache 1`, sharing
  pattern mostly `off` with a few `full` entries (pattern slots 5, 12, ...); GDP (`gdp.*`): 24 qk/v
  heads, qk 128, v 64, conv kernel 4, `output_gate mamba2`, decay softplus, 3 Householder
  reflections; wide residual (3 residuals, retention init 0.999/max forget 0.1).
- **vision tower present** (Pixtral-style): 30 layers, hidden 2048, intermediate 6144, 16 heads,
  image size 1540, patch 14, spatial merge 2, `mm_projector patch_merge`, image token ids 10/12/13
  (vision weights 3.11 GiB placed host RAM; **not exercised** in this slice — text-only chat).
- **MTP** (`mtp.*`): 1 layer, depth 3, `is_moe 1`, shortcut MoE, DSA topk 2048/4 heads/128,
  `fp8_indexer 1`, `fp8_kv_cache 0`, norm strategy megatron.
- recipe (21 lines): all trunk + MTP linears `rtn codes=i8 group=128 scale=bf16 transform=fwht128
  clamp=sym rule=search`; `output.weight` `rtn codes=i8 group=128 scale=bf16 clamp=sym rule=search`
  (**unrotated** lm_head, `unemb_logits_in_fp32 1`); `mtp.draft_head.weight`
  `rtn codes=u2 zero=u8 group=128 scale=f16 rule=search`; routed experts `mxfp4`. Metadata also
  carries `quantization.qscheme_act BLOCK / qformat_weight fp8_e4m3 / ue8m0_for_qscales 1`.

## 2. Startup highlights (`/tmp/mac119-mistral.log` / prof log)

- `radiance 2.14.0`, plugins `libr4d@0.5.0,libref@0.1.0,spechub@0.1.0`, architecture plugin
  `mistrallarge5@0.1.0`, kernels dir as config.
- **declare: 1832 ops, 60658 weights, 115 buffers, 6 KV groups**; `loaded on card(s) 0 in 3.9 s,
  holding 53.30 GiB a card`; `server: listening http://0.0.0.0:8020 (36 threads, up to 72)`.
- load: `one pass over the container, 55.13 GiB read in 2.3 s (25.3 GB/s); 60658 weights, 55.13 GiB
  placed from 55.13 GiB of container read`.
- placement: `vram_weights 50.52 GiB` (static 4.30 GiB + experts 46.22 GiB, whole expert plane
  resident), `vram_kv 461.00 MiB`; `container on disk 0 B`; token embedding 1.50 GiB and encoder
  towers 3.11 GiB in the pinned host pool (`host_pool 36.61 GiB budget`; `pinned by this process
  36.84 GiB`); `experts-from-host note: 102.00 MiB`; weights by tier: `VRAM 50.42 GiB, host pool
  4.71 GiB, container on disk 0 B`; `static 4.30 GiB`; `claimable 373.54 GiB`, `unusable 322.56 GiB`
  unplaced on a 512 GiB card (`already held 104.02 GiB`, headroom 96 MiB).
- KV: `kv_gdp_state linear 32 layers state 24.00 MiB (2 slots = 48 MiB)`, `kv_gdp_conv conv 32 layers
  10.31 MiB`, `kv_sdsa_core full 8 layers page 66 KiB (4100 blocks = 264.26 MiB)`, `kv_sdsa_index
  full 9 layers 18.56 KiB (74.32 MiB)`, `mtp.kv_sdsa_core full 1 layer 16 KiB (64.06 MiB)`; total
  460.96 MiB at 65 600 tok, `kv-cache-dtype fp8`.
- speculation: `MTP coupled LIVE: 7 linear round(s) ... maximal coupling at the verify`; draft depth
  adaptive 1..7 (stop 0.90, lag 1, load-aware from 4); `--draft-hybrid on`.
- WARN: `1048 declared op(s) resolve to a reference implementation (libref, spechub) and
  --debug-accept-reference-kernels was passed ... 44 distinct op(s) run the naive generic
  implementation`. Kernel selection: `libr4d 776, libref (host) 1766, spechub 8, spechub (host) 8
  op bands`.
- **host-only ops** (resolved a host kernel, no device one): `embed_lookup, rmsnorm_p, mul_weight,
  pixtral_rope, embed_attn, silu, mul, pixtral_merge, gelu_tanh, scatter_rows, hc_enter, wres_read,
  rmsnorm_quant_fp8, gemm_nt_q, ple_conv, gdp_update, gdp_chunk, wres_write, relu2_clamped,
  router_sigmoid_topk, kv_store_fp8ds, layernorm, dsa_quant, dsa_index_store, cast, dsa_token_score,
  dsa_token_select, mqa_attn_sparse, logits_gemm, quant_act_i8, row_topk, logit_rerank,
  sample_penalties, sample_dry, sample_ngram_ban, sample_temp, sample_mask, sample_topk, sample_topp,
  sample_minp, sample_typical, sample_xtc, sample_pick, sample_logprobs`.
- **host-site execution: 2 of 1832 declared ops have no host kernel**: `moe_scatter_inv,
  moe_gather_inv` (device rows; tiny in profile).
- The `W ... 44 distinct op(s)` set is **exactly** the host-only list above. Mistral-relevant
  members: `gemm_nt_q, mqa_attn_sparse, logits_gemm, gdp_chunk, gdp_update, ple_conv,
  rmsnorm_quant_fp8, relu2_clamped, wres_write, wres_read, moe_gemm_q, quant_act_i8,
  router_sigmoid_topk, row_topk, ...`. **`gemm_nt` and `rmsnorm` are not in it**: Metal has device
  rows for them and the profile reports `site=dev` (§4), yet their prefill share is still heavy.
- **No RAD_E_UNSUPPORTED after the fixes below**; there was no hang at weight load.

### Blockers found and fixed to get the first serve

1. **Declare gate refused `had_quant_act_i8g`.** `arch/common/rad_linear.h` gates the IQ8R trunk
   on `rad_op_declared(b, "had_quant_act_i8g")`, which asks for a **device** row even when
   `--debug-accept-reference-kernels` would let the op fall back to libref. The Mac Metal `libr4d.so`
   had no row for it (Metal rows are DS41-only), so declare returned `unsupported` and no model
   started. Fix (commit `4aa1c258`, `libr4d/r4d_ds41_ggml_metal_rows.cpp`): add two Metal rows
   `had_quant_act_i8g` (group 128) and `had_quant_act_iq8r` (group 256) whose launcher is a
   **CPU-side implementation over unified memory** (the reference's bf16→f32, 128-wide FWHT per
   128, amax/127, round-to-nearest-even int8; stream sync before the CPU read), exact libref math.
   This is an unlock row, not a shader; it costs only 0.3–0.4% of prefill and negligible decode.
2. **`ref_gdp_update` refused the M=8 verify step (`shape this kernel does not serve`).** The
   `gdp_update` verify path runs in `state_form=anchor` (`num-speculative-tokens: 7` → 1+7 = 8
   rows); with anchor the state index has the 6 anchor/factor columns, and rows are bounded by
   `rad_gdp_anchor_tmax(K=128,V=64,householder=3)=14`. `libref/ref_gdp.cpp`'s `gdp_parse` still
   applied the `per_candidate` width checks (`na > width`, `verify && e0-b0 > width`) to anchor
   (8 > 6 → RAD_E_SHAPE) at the first decode verify (`M=8`, `mode=verify`, operands bf16[8,3072]
   ... i32[1,6] ...). Fix (commit `4aa1c258`): apply those width checks only when not anchor.
   `libref` rebuilt; the same run then completed.

## 3. Run numbers (Mac `:8020`, profiled unless marked)

| prompt | prompt tokens | prefill (ms/tok) | prefill tok/s | gen tokens | decode (ms/tok) | decode tok/s | ttft / total | draft |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| short "Say hi" (unprofiled) | 21 | 11 631.7 (553.9) | 1.81 | 8 | 6 928.3 (989.8) | 1.01 | 11.63 s / 18.56 s | 7 drafted / 7 accepted |
| 3.8k-char scene prompt | 760 | 170 451.4 (224.3) | 4.46 | 16 | 19 638.6 (1 309.2) | 0.76 | 170.45 s / 190.09 s | 16 / 14 |
| 10.5k-char scene prompt | 2 019 | 532 056.7 (263.5) | 3.80 | 16 | 21 795.1 (1 453.0) | 0.69 | 532.06 s / 553.85 s | 17 / 12 |

- `profile-ops: true` (yaml) + `RADIANCE_PROFILE_EVERY=1`: prints per-op tables (with
  synchronisations, so not comparable with an unprofiled run). The short row is the only unprofiled
  number; profiled decode is slower (0.76 vs 1.01 tok/s at near-empty prompts).
- Decode verify MTP works: `draft_n_accepted` 14/16, 12/17, step increments show the verify rows at
  M=8; single full verify step cost 5.4–6.4 s at 760 / 6.4–7.1 s at 2019 (draft-only steps ~1.6 s).
- `logits` / sampler note: the checkpoint states no sampling; requests without sampler fields run
  temp 1.0 / top_k 0 (warning). All sanity calls below set `temperature: 0.0,
  reasoning_effort: "low"`.

## 4. Profile — where the time goes

All values are the radiance per-op table's `total ms` summed over sites; **shares are of that
step's total**. `profile-ops` caveat applies (`++` synchronisations).

### First snapshot of the 760-prompt request (prefill-dominated: 176.3 s cumulative, ttft 170.45 s)

| op | ms | share | calls (per-op total) | notes |
|---|---:|---:|---:|---|
| **`gemm_nt_q`** | **90 705** | **51.4%** | 648 | 208 sites; every IQ8R trunk linear + MTP draft head (`N=18432 K=3072 dtype=i8a8h group=128`, 1.5 s/site/3 calls; `mtp.draft_head` `w2a8` 2.2 s/6 calls) — libref CPU |
| **`mqa_attn_sparse`** | **29 931** | **17.0%** | 30 | 9 SDSA sites ×3 calls (30 calls, ~1.0 s/call); `heads=16 head_dim=256 bfs=16 kv=fp8_ds` (bf16 q/k/v) — libref CPU |
| `gemm_nt` | 12 570 | 7.1% | 62 | 41 sites; dominated by `blk.*.gdp_ab.weight` (N=96 K=3072 bf16, 0.4 s each ×32) |
| `rmsnorm` | 11 265 | 6.4% | 225 | 68 sites ×3 calls; `mtp.enorm` 1.009 s (6 calls, 168 ms/call), latent_norm ~0.36 s/site — Metal row (`site=dev`) but slow |
| `gdp_chunk` | 7 103 | 4.0% | 32 | 32 sites ×1 call, 223 ms each (heads 24, k 128, v 64, hh 3) |
| `ple_conv` | 7 077 | 4.0% | 32 | 32 sites ×1 call, 4-tap conv+SiLU n=16896 (GDP input) |
| `logits_gemm` | 4 426 | 2.5% | 3 | `N=262144 K=3072` output.weight, 1.47 s/call — libref CPU |
| `relu2_clamped` | 3 950 | 2.2% | 192 | 62 sites ×3 calls, n=4096 limit16 round1 |
| `moe_gemm_q` | 3 906 | 2.2% | 180 | 58 sites ×3 calls, `N=4096 K=768 n_expert=512 top_k=10 group=128 dtype=mxfp4a8` — libref CPU |
| `wres_write` | 1 758 | 1.0% | 216 | 72 sites ×3 calls, n=3072 streams=3 |
| `rmsnorm_quant_fp8` | 1 454 | 0.8% | 300 | 100 sites ×3 calls, n=3072 group=128 |
| `wres_read` | 729 | 0.4% | 303 | 101 sites ×3 calls |
| **`had_quant_act_i8g`** | **623** | **0.4%** | 612 | 198 sites ×3 calls; our CPU Metal row (unlock); n up to 12288 |
| `gdp_update` | 277 | 0.2% | 64 | 32 sites ×2 calls, 8.7 ms each (MTP anchor verify? prefill adds) |
| `quant_act_fp8` | 129 | 0.1% | 288 | 90 sites ×3 calls, n=4096 group=32 ue8m0=1 |
| others < 0.1% | — | — | — | router_sigmoid_topk 106, mul_weight 76, act_mul 76, moe_scatter_inv 51, row_topk 36, ... |

### Decode verify steps (760-prompt request; consecutive-table deltas)

| op | step 2 (5 427 ms) | step 3 (6 373 ms) | notes |
|---|---:|---:|---|
| **`gemm_nt_q`** | **2 845.4 (52.4%)** | **3 273.4 (51.4%)** | 232 calls each (verify+single draft round) |
| **`logits_gemm`** | **1 463.8 (27.0%)** | **1 570.9 (24.7%)** | 1 call each, ~1.5 s (lm_head int8) |
| `mqa_attn_sparse` | 338.3 (6.2%) | 651.7 (10.2%) | 12 calls each, SDSA over growing KV |
| `rmsnorm` | 409.7 (7.5%) | 372.5 (5.8%) | 89 calls each |
| `gdp_update` | 156.4 (2.9%) | 243.9 (3.8%) | 32 calls each, anchor verify |
| `moe_gemm_q` | 47.7 (0.9%) | 50.3 (0.8%) | 64 calls each |
| `relu2_clamped` / `row_topk` / `act_mul` / `quant_act_fp8` | 25 / 24 / 24 / 37 | 46 / 24 / 24 / 23 | small |

The 2019-prompt decode increments match (~6.44 s each verify; `gemm_nt_q` 47.6%, `logits_gemm`
23.5%, `mqa_attn_sparse` 17.0%, `rmsnorm` 5.8%, `gdp_update` 2.7% at 2k context; attention grows
with context: 1.09–1.70 s/verify step).

### 2019-token prefill (delta vs prior request snapshot; 531.9 s = ttft 532.06 s)

| op | ms | share | calls |
|---|---:|---:|---:|
| **`gemm_nt_q`** | **227 557** | **42.8%** | 425 |
| **`mqa_attn_sparse`** | **204 593** | **38.5%** | 18 |
| `ple_conv` | 21 557 | 4.1% | 32 |
| `gdp_chunk` | 19 650 | 3.7% | 32 |
| `gemm_nt` | 12 580 | 2.4% | 50 |
| `rmsnorm` | 10 524 | 2.0% | 136 |
| `relu2_clamped` | 10 205 | 1.9% | 124 |
| `wres_write` | 4 558 | 0.9% | 144 |
| `act_mul` | 3 844 | 0.7% | 64 |
| `rmsnorm_quant_fp8` | 3 814 | 0.7% | 200 |
| `gemm_nt_f32` | 2 966 | 0.6% | 58 |
| `logits_gemm` | 2 875 | 0.5% | 2 |
| `moe_gemm_q` | 2 868 | 0.5% | 116 |
| `wres_read` | 1 884 | 0.4% | 202 |
| `had_quant_act_i8g` | 1 597 | 0.3% | 405 |
| (`dispatch`: 2 prefill chunks not 3; attention is quadratic → 2k prompt per-token prefill +17% vs 760) |

Cumulative whole 760 request (189 719 ms): `gemm_nt_q` 97 993 (51.7%), `mqa_attn_sparse`
30 944 (16.3%), `gemm_nt` 12 583 (6.6%), `rmsnorm` 12 423 (6.5%), `logits_gemm` 7 461 (3.9%),
`gdp_chunk` 7 103 (3.7%), `ple_conv` 7 077 (3.7%), `relu2_clamped` 4 021 (2.1%), `moe_gemm_q`
4 005 (2.1%), `wres_write` 1 785 (0.9%), `rmsnorm_quant_fp8` 1 478 (0.8%), `wres_read` 740 (0.4%),
`gdp_update` 677 (0.4%), `had_quant_act_i8g` 649 (0.3%), `quant_act_fp8` 190 (0.1%).

## 5. Quality sanity (chat, temp 0.0, `reasoning_effort: low`)

| prompt | answer (content) | tokens | check |
|---|---|---:|---|
| "What is the capital of France? Answer with one word." | `Paris` | 20 gen (18 reasoning) | instruction following + knowledge OK |
| "Compute 17 * 23. Reply with just the number." | `391` | 21 gen (19 reasoning) | math OK |
| "Name three primary colors, separated by commas." | `Red, green, blue` | 43 gen (37 reasoning) | instruction OK |
| "Give one reason why a person might keep cash at home instead of a bank. Reply in one short sentence." | `They may keep cash at home for easy access during emergencies or bank outages.` | 72 gen (55 reasoning) | no refusal, coherent |

(An earlier 48-token cap on the cash prompt hit `finish_reason=length` while still reasoning;
96-token cap completed. The model reasons before answering under this template; `low` is the
shortest setting this template honours.) All 4 answered, none refused; answers are content-correct.
The 760/2019 perf calls had `max_tokens=16` and echoed the repeated prompt text (expected). The
`reasoning_tokens` counters confirm the template's `[THINK]` block.

## 6. Ordered Metal-row port plan (measured shares)

Two facts frame the order: (a) the table's **largest missing rows are generic host-only ops** that
Mistral shares with no Metal row (`gemm_nt_q`, `logits_gemm`, `mqa_attn_sparse`); the two other big
generic prefill rows (`rmsnorm`, `gemm_nt`) *do* have Metal rows but are slow at Mistral's shapes.
(b) The task's "Mistral-only" ordering (gdp, sdsa, i8-had, wres, MoE, MTP) must be read within those.

**Overall order by measured wall share:**

1. **`gemm_nt_q`** (IQ8R trunk + MTP linear: `dtype=i8a8h group=128` bf16 scales + `w2a8` draft head)
   — **51.4%** of 760-prefill (42.8% at 2k), **41–52%** of every decode verify step (2.85–3.27 s
   each). 208 sites, N up to 18432 (draft head 262144), K 3072, M from 8 to ~760. This is the
   single biggest port by far; pair it with a real Metal `had_quant_act_i8g` row / fuse the FWHT
   quantiser into the GEMM (currently our CPU unlock row, 0.3–0.4%).
2. **`logits_gemm`** (`N=262144 K=3072` unrotated int8 lm_head bf16 output) — **24.7–29.5% of each
   decode verify step** (1.46–1.57 s) and **22.2–23.5%** in the 2k decode steps; 0.5–2.5% prefill,
   and it is host-only (libref).
   Huge decode / TTFT tail; port early even though its prefill share is low.
3. **`mqa_attn_sparse`** (SDSA attention; bf16 q/k/v, fp8_ds KV; 8 core + 9 index layers + MTP) —
   **17.0%** of 760-prefill (30.0 s) and **38.5%** of 2k-prefill (204.6 s); **6–24%** of decode
   verify (0.34–1.70 s, grows with context). The `sdsa` family (`mqa_attn_sparse` dominant;
   `kv_store_fp8ds`, `dsa_token_*`, `dsa_index_store`, `dsa_quant` are each ≤0.05%).
4. **`gemm_nt`** (bf16 `blk.*.gdp_ab` [a|b] projection, N=96 K=3072, plus 9 small sites) — **7.1%**
   of 760-prefill (12.57 s; ~0.4 s ×32 sites); fused into `gdp_update` anchor on decode so only
   prefill. A Metal row already exists (`site=dev`); the small-N GEMM itself costs ~0.4 s/site at
   this shape, so this is a row **retune/fusion** target, not a missing row. First call out for the
   **gdp** family: the `gdp` prefill group (`gemm_nt` ab + `gdp_chunk` 4.0% + `ple_conv` 4.0% +
   `gdp_update` 0.2%) = **15.3%** of 760 prefill (27.0 s) and 10.2% at 2k; on decode `gdp_update`
   alone is **2.7–3.8%** (0.16–0.24 s/step). `gdp_chunk` and `ple_conv` are each ~7.1 s prefill
   (both libref).
5. **`rmsnorm`** + **`rmsnorm_quant_fp8`** — **6.4% + 0.8%** of 760 prefill (11.3 + 1.45 s; 68/100
   sites) and **5.8–7.5%** of decode verify (0.37–0.41 s/step); 2.0% + 0.7% at 2k. `rmsnorm` is a
   Metal row already (`site=dev`) but costs 168 ms/call on `mtp.enorm` (1.0 s) and ~0.12 s/call on
   latent norms (~0.36 s/site) — a row retune target; `rmsnorm_quant_fp8` is libref (host-only) and
   should ride with the `gemm_nt_q` activation quantisation.
6. **`relu2_clamped`** (squared-relu clamped, n=4096) — 2.2% of 760 prefill (3.95 s), 1.9% at 2k
   (10.2 s), 0.5–0.7% decode; cheap elementwise row.
7. **`moe_gemm_q`** (MXFP4 routed experts: 512 experts, top-10, N=4096 K=768, group=128 mxfp4a8) —
   **2.2%** of 760 prefill (3.91 s), 0.5% at 2k (2.87 s), **0.7–0.9%** decode (48–50 ms/step);
   companion `moe_scatter_inv`/`moe_gather_inv` are device rows and tiny (51 / -1 ms). This is the
   "MoE" family; all MTP MoE experts use the same op.
8. **`wres_write`** (1.0% prefill, 0.9% at 2k) + **`wres_read`** (0.4% prefill, 0.4% at 2k) —
   "wres" family total ~1.4% prefill, ~0.02% decode (not in decode top); 72 + 101 sites.
9. **`had_quant_act_i8g`** — 0.4% of 760 prefill (0.62 s; 198 sites), 0.3% at 2k; decode invisible
   (our CPU row). Port the real Metal kernel together with item 1 (fuse/chained); `quant_act_fp8`
   (90 sites, n=4096 group=32) is 0.1% prefill / 0.3–0.7% decode.
10. **MTP-specific rows** — no heavy MTP-only op: `mtp_couple_propose` is 0.2 ms (already device);
    MTP's cost sits inside shared rows (`gemm_nt_q` draft_head 2.2 s at 760 prefill, `rmsnorm`
    mtp.enorm 1.0 s, `mqa_attn_sparse` for the MTP layer) and in the coupled verify M=8 rows.
    MTP acceptance is healthy (14/16, 12/17, 7/7). Port only after 1–5; the draft chain benefits
    automatically when `gemm_nt_q` / `rmsnorm` / `mqa_attn_sparse` land.

**Within the task's Mistral-only names (measured):** `sdsa` (17–38.5% prefill + 6–24% decode) >
`gdp` family (15.3% prefill @760, 10.2% @2k; 2.7–3.8% decode) > `MoE` (2.2% prefill @760, 0.5%
@2k, 0.7–0.9% decode) > `i8-had` (`had_quant_act_i8g` 0.4% prefill, decode negligible) > `wres`
(1.4% prefill, decode negligible) > `MTP` (≈0.1% direct). The suggested list said "gdp first,
sdsa …": by measure the GDP prefill ops themselves are 7.1+7.1=14.2 s across 64 calls while SDSA
`mqa_attn_sparse` is 29.9 s across 30 calls at 760 (and 204.6 s at 2k); the single most valuable
"gdp" first target is actually the shared `gemm_nt` ab-projection row (12.6 s) and the `gemm_nt_q`
trunk row above all.

**Unverified / caveats:**
- Profile numbers include `profile-ops` synchronisation overhead and are not comparable with an
  unprofiled run (measured warning, spec §16). The 760 prefill table sum (176.3 s) vs ttft
  (170.45 s) differ by profiling print timing; 2019 prefill delta (531.9 s) matches ttft 532.06 s.
- `had_quant_act_i8g` has a CPU launcher, not a Metal shader; correctness is exact by construct,
  speed is CPU. It also bypasses the libref reference-kernel path for that one op.
- `gemm_nt_q`, `logits_gemm`, `mqa_attn_sparse`, `gdp_*`, `moe_gemm_q`, `wres_*`, `relu2_clamped`,
  `rmsnorm_quant_fp8` are not Mistral-only ops and are host-only: Metal `libr4d` has no row for
  them (its 776 kernel bands are DS41 shapes) → libref. `rmsnorm` and `gemm_nt` *are* existing
  Metal rows (`site=dev`) but unexpectedly slow at the Mistral shapes (0.17 s/call rmsnorm, 0.4 s/call
  gdp_ab gemm_nt) → those are retune/fusion items, not missing rows. Whether another slice calls
  them Metal rows or shared rows, they are the measured wall.
