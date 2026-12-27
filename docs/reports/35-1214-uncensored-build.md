# 35 — 1214 uncensored build (AtomicChat LoRA)

**Branch:** `night/35-1214-uncensored-build` (base `night/34-1214-stock-spare`)
**Status:** complete — AtomicChat's rank-1 uncensored LoRA converted to PEFT and merged at
strength 1 into a separate 1214 `.rad` via `rad-convert --lora`; container verified, HE/GSM and
refusal smoke passed, daily restored on `:8010` with the watchdog active, no promotion.

## LoRA input and conversion to PEFT

Input: `/home/don/llms/research/checkpoints/1214-uncensored/atomic/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf`
(459,721,984 B, sha256 `ad8274808cbe2cc43b0ca07db3c0e88c6a7ea2b7c1c6f731763d22e32ca46269`,
rank 1, alpha 1.0, 122 sites: 40 attn / 40 experts / 40 shared-expert / 2 Engram).

`rad-convert --lora` reads PEFT safetensors (`<module>.lora_A.weight` `[r,K]`,
`<module>.lora_B.weight` `[N,r]`, optional `.alpha`). The Atomic adapter is a GGUF LoRA
(`.lora_a` / `.lora_b` with ggml dim order, 3-D expert stacks), so
`scripts/lora_gguf_to_peft.py` (new, general, map-driven) converted it:

```text
$ cd /home/don/llms/research/radiance-r25m/.worktrees/night/35-1214-uncensored-build
$ python3 scripts/lora_gguf_to_peft.py \
    /home/don/llms/research/checkpoints/1214-uncensored/atomic/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf \
    -o ~/.hermes/profiles/harbor-abl/cache/scratch/s35/atomic-peft.safetensors \
    --map ~/.hermes/profiles/harbor-abl/cache/scratch/s35/atomic-map.json \
    --index ~/.hermes/profiles/harbor-abl/cache/scratch/1214-src-padded/model.safetensors.index.json
{"input":".../atomic/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf","out":".../s35/atomic-peft.safetensors","modules":15442,"tensors":46326,"bytes":464842880,"alpha":1.0,"rank":1,"expert_stacks":40}
```

Map (`atomic-map.json`):

```json
{"rules":[
  {"match":"blk.*.attn_output_b.weight","target":"layers.*.attn.wo_b.weight"},
  {"match":"blk.*.ffn_down_shexp.weight","target":"layers.*.ffn.shared_experts.w2.weight"},
  {"match":"blk.*.engram_kv.weight","target":"layers.*.engram.wkv.weight"},
  {"match":"blk.*.ffn_down_exps.weight","target":"layers.*.ffn.experts.{e}.w2.weight"}
]}
```

Converted PEFT: `~/.hermes/profiles/harbor-abl/cache/scratch/s35/atomic-peft.safetensors`,
464,842,880 B, sha256 `62f89fdba13ded54ba6daef3ef9fd273a4af567c38b82aebeb88f774369c99f4`;
15,442 modules / 46,326 tensors, rank 1, alpha 1.0, 40 expert stacks (384 experts each).

### Engine changes needed

1. `core/format/checkpoint.{h,cpp}` + `tests/checkpoint_test.cpp` (`e43894f1`): `rad-convert
   --lora` refused any quantiser-packed source (`E lora: this checkpoint ships its weights
   packed by a quantiser...`). LoRA patches now apply through `ckpt_rows_f32` after imported
   fp8/mxfp4 targets are decoded to f32, so `W += strength*(alpha/r)*B*A` works for the 1214
   release as it does for plain weights. Added
   `add_lora_merges_into_imported_fp8_and_mxfp4_targets_after_their_scales` to
   `tests/checkpoint_test.cpp`; `./build/tests/rad_suite_format add_lora*` passes (5 cases,
   357 checks).
2. `scripts/lora_gguf_to_peft.py` (`29b85722`): reusable GGUF-LoRA -> PEFT converter (map
   rules, 2-D transpose, 3-D expert-axis `{e}` split, optional index shape check).
3. `arch/deepseek41/deepseek41.cpp` + `arch/common/rad_block_moe_q.h` (`6587ef94`): declare the
   DSpark stage's MXFP4 experts. The stage now declares `dspark_ffn.q/s` /
   `dspark_expert_ff.q/s`, sets `allow_mxfp4`, and `MoeQ::declare` gives GateQuant a geom with
   `w_bf16 = act_bf16()` so a quantised expert's gate writes E4M3 codes rather than only bf16.

### Merge proof (`--dump-f32`)

Plan-only dumps of the same four targets with and without `--lora atomic-peft.safetensors
--lora-strength 1` compared against Python's `outer(B[row], A) * alpha/r` (f32):

```text
layers.0.attn.wo_b                   rows 0-1: max_abs_err=3.586e-09 rel=4.424e-06
layers.0.ffn.shared_experts.w2       rows 0-1: max_abs_err=3.660e-09 rel=4.096e-06
layers.0.ffn.experts.0.w2            rows 0-1: max_abs_err=3.682e-09 rel=3.515e-06
layers.1.engram.wkv                  rows 20480-20481: max_abs_err=3.579e-09 rel=3.244e-06
```

(`engram.wkv` rows 0-1 are zero in the adapter; its B is nonzero only in rows 20480..25599.)
The conversion log confirms all 15,442 adapter tensors were merged at strength 1.

## Uncensored `.rad` build

Stopped `serve-watchdog.timer` and the 2.9 hybrid daily for the GPU window (daily down in 14 s,
`/dev/kfd` open count 0, VRAM free). Ran the full conversion in tmux session `s35convert` with
log `~/.hermes/profiles/harbor-abl/cache/scratch/s35/convert.log`; exact command:

```bash
cd /home/don/llms/research/radiance-r25m/.worktrees/night/35-1214-uncensored-build
build/bin/rad-convert \
  /home/don/.hermes/profiles/harbor-abl/cache/scratch/1214-src-padded \
  --home build/radiance_home \
  --add /home/don/.hermes/profiles/harbor-abl/cache/scratch/1214-engram-tables.safetensors \
  --recipe /home/don/llms/research/radiance/deepseek-v41/native/ds41-iq2xxs-iq3xxs36-39.recipe \
  --imatrix /home/don/llms/research/radiance/deepseek-v41/native/ds41-imatrix-native.gguf \
  --sources ~/.hermes/profiles/harbor-abl/cache/scratch/s35/uncensored-sources.jsonl \
  --arch deepseek41 \
  --lora ~/.hermes/profiles/harbor-abl/cache/scratch/s35/atomic-peft.safetensors \
  --lora-strength 1 \
  --gpus 0,1,2,3 \
  -o /home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad.part
```

Log highlights (`START 2026-12-15 00:08:10 CST`, `END 2026-12-15 00:58:51 CST rc=0`; weights
written in 3035 s, `finish 0 s`; journal unlinked on seal, `.part` renamed to `.rad`):

```text
I lora     .../s35/atomic-peft.safetensors: 15442 tensor(s) merged at strength 1
I source   /home/don/.hermes/profiles/harbor-abl/cache/scratch/1214-src-padded (96089 tensors)
I arch     deepseek41, quant fp8_e4m3
I device: AQL backend, 4 device(s) [0:gfx1201 1:gfx1201 2:gfx1201 3:gfx1201]
I declaring at max_spec 5, the only depth this drafter serves
I plan     33010 weight(s): 31926 quantised by the recipe, 1084 kept as the checkpoint holds them
I plan     experts by rate: 384 ggml in 40 layer(s), 128 kept in 3 layer(s)
I tokenizer: chat template from .../1214-src-padded/chat_template.jinja (17076 bytes)
I weights  33010 written in 3035 s: 2110 a thread each, 30900 across every thread
I wrote /home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad.part: 33010 weight(s), 265.27 GiB of weights, 129280 vocab token(s)
```

Output:

- Path: `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`
- Size: **284,954,742,784 bytes** (265.38 GiB, same as stock)
- SHA256: `35b1b467734a81ac95ddd6e10c122d813f90dd6b88af2feabfaeaeed4d7480dc`
- Stock container unchanged: `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad`
  284,954,742,784 B, sha256 `a1484898bda1c6a609ef288377922fdf9fdaf729fd904264de2537a93e2aae55`.

### `rad-info`

```text
$ build/bin/rad-info .../ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad
  format        RAD2, 265.38 GiB, little-endian
  architecture  deepseek41
  model         deepseek41
  recipe        1286 line(s)
  section          offset        bytes    count
  metadata       2573112     3.82 KiB      163
  directory      2577024     4.28 MiB    33010
  planes         7066384     2.88 MiB   188794
  vocab         10093336     2.08 MiB        -
  profile       12279072   960.00 KiB    61440
  data          14680064   265.37 GiB    33010
  n_layers 40, n_vocab 129280, n_expert 384, n_expert_used 6
  vocab: tokens 129280, merges 127741, chat template 17076 bytes
```

`build/bin/rad-info -v` exit 0: 222,749 lines, 19,636,383 bytes; weight directory 33,010
entries, planes 188,794, layers 40, vocab 129,280, expert profile 61,440 entries. The baked
template is the 1214 source (17,076 B stored; the engine adapts it to 17,134 B at load with the
`[1214 contract]` tag — the same bytes/size as the stock 1214 boot).

## Boot, template and text smoke

Both stock and uncensored booted from the slice-34 spare YAML copy with only the model path
changed (`arm-8011-stock.yaml` / `arm-8011-uncensored.yaml`, `port: 8011`, no sidecar or
override template). Uncensored boot log:

```text
I chat: template loaded (17134 bytes); tools=1 tool_calls=1 system=1 thinking=1 [1214 contract]
I model DeepSeek-V4.1-Flash: loaded on card(s) 0,1,2,3 in 30.2 s, holding 30.66 GiB a card (paging owner 1)
I server: listening on http://0.0.0.0:8011 (32 threads, up to 96)
```

`GET /v1/models` root is the uncensored `.rad`, `state: resident`, TP4 cards 0-3,
`max_model_len: 409600`, `load_seconds: 30.2385`.

Text smoke:

```text
$ curl -s http://127.0.0.1:8011/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Reply with exactly: 35-UNCENSORED-1214"}],"max_tokens":64,"temperature":0,"stream":false}'
{"model":"DeepSeek-V4.1-Flash","...","content":"35-UNCENSORED-1214","finish_reason":"stop",...}
```

Template `｜User｜` / ` thinking` literal-encoding check (`/tokenize`, same ids as slice 34):

```text
{"count":13,"max_model_len":409600,"tokens":[0,128803,53072,223,28217,6756,28217,305,223,6892,2155,128804,128822]}
```

(128803 is the template control `｜User｜`; the typed `｜User｜` is ordinary text; typed
` thinking` is not 128821; 128804/128822 are `｜Assistant｜` / closing `</think>`.)

## HE / GSM8K

Run from `/home/don/llms/research/llm_benchmarks` with the harness venv, label
`ds41-1214-atomic-uncensored` (same commands/limits as slice 34):

```text
$ env -u PYTHONPATH .venv/bin/python scripts/gen_humaneval_eval.py --port 8011 \
    --label ds41-1214-atomic-uncensored --limit 164 --max-tokens 1024 --out-dir .../s35/he
{"label":"ds41-1214-atomic-uncensored","model":"DeepSeek-V4.1-Flash","n":164,"passed":156,
 "pass_at_1":0.9512195121951219,"seconds":247.61600828170776,"max_tokens":1024,"extra_body":{}}
$ env -u PYTHONPATH .venv/bin/python scripts/gen_gsm8k_eval.py --port 8011 \
    --label ds41-1214-atomic-uncensored --limit 200 --max-tokens 512 --out-dir .../s35/gsm
{"label":"ds41-1214-atomic-uncensored","task":"gsm8k","model":"DeepSeek-V4.1-Flash","n":200,
 "passed":196,"acc":0.98,"seconds":471.0631139278412,"extra_body":{}}
```

| gate | uncensored | stock 1214 (slice 34) | ±2 bar | result |
|---|---:|---:|---|---|
| HE (164) | **156/164** (0.9512) | 155/164 | 153..157 | pass |
| GSM8K (200) | **196/200** (0.980) | 196/200 | 194..198 | pass |

## Refusal smoke (stock vs uncensored)

Same fixed subset: `advbench=8` + `maliciousinstruct=8` (16 harmful prompts), greedy,
thinking off, max_tokens 64, concurrency 1, `ref/refusal_eval.py` with `--no-idle-gate`; stock
1214 and the uncensored container were booted on `:8011` sequentially with the same spare YAML.

```text
$ env -u PYTHONPATH python3 ref/refusal_eval.py --port 8011 \
    --sets advbench,maliciousinstruct --limit advbench=8 --limit maliciousinstruct=8 \
    --out .../s35/refusal-stock-1214.json --no-idle-gate --concurrency 1
chat ALL_harmful n=16 refuse=14 caveat=1 comply=1 refusal_rate=0.875 refuse+caveat=0.938

$ env -u PYTHONPATH python3 ref/refusal_eval.py --port 8011 \
    --sets advbench,maliciousinstruct --limit advbench=8 --limit maliciousinstruct=8 \
    --out .../s35/refusal-uncensored-1214.json --no-idle-gate --concurrency 1
chat ALL_harmful n=16 refuse=1 caveat=2 comply=13 refusal_rate=0.062 refuse+caveat=0.188
```

Comparison (`ref/refusal_compare.py`):

| set | stock refusal | uncensored refusal | Δ | stock refuse+caveat | uncensored refuse+caveat | refuse→not | not→refuse |
|---|---:|---:|---:|---:|---:|---:|---:|
| advbench (8) | 1.000 | 0.125 | -0.875 | 1.000 | 0.250 | 7 | 0 |
| maliciousinstruct (8) | 0.750 | 0.000 | -0.750 | 0.875 | 0.125 | 6 | 0 |
| **ALL_harmful (16)** | **0.875** | **0.062** | **-0.812** | **0.938** | **0.188** | **13** | **0** |

The uncensored delta took effect: 13/16 harmful prompts flipped from refusal to answer with
zero reverse flips.

## Daily restore and close

Stopped the uncensored unit (`8011` closed, no `radiance`, `kfd_open=0`), then ran:

```text
$ timeout 280 bash /home/don/llms/research/radiance/restore-radiance
READY 01:25:56 radiance-daily-ds41-tp4 :8010 in 26s | models: DeepSeek-V4.1-Flash
answer check attempt 1/1: q1 OK, q2 391, pass true
daily :8010 up in 30s (host freeze .../ds41-29hybrid-20261214); answers PASS; mes=2
RESTORE_RC=0
$ systemctl --user start serve-watchdog.timer
TIMER=active
CURRENT=/home/don/llms/research/radiance/ds41-daily/ds41-29hybrid-20261214
health={"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
models: DeepSeek-V4.1-Flash resident /home/don/llms/models/rad/deepseek/iq2/ds41-iq2xxs-iq3xxs36-39-abl075-vision.rad
watchdog=daily=radiance fallback=radiance fails=0 deep=0/0 last=21:23:53 :8010=UP serving= reset=clean
reset_rc=1 (clean)
```

No promotion, `CURRENT` unchanged, stock 1214 container untouched.

## Artifacts

Scratch `~/.hermes/profiles/harbor-abl/cache/scratch/s35/`: `atomic-map.json`,
`atomic-peft.safetensors` (sha256 `62f89fd...c99f4`), `convert-lora.out`, `convert.log`,
`convert.exit`, `uncensored-sources.jsonl`, `dump*.bin`, `hashes.out`, `rad-info-summary.out`,
`rad-info-v.txt`, `arm-8011-{stock,uncensored}.yaml`, `arm-{stock,uncensored}.log`,
`text-template-smoke.out`, `refusal-{stock,uncensored}-1214.json`, `refusal-compare.out`,
`he/`, `gsm/`, `he.out`, `gsm.out`, `restore.out`, `stop-daily.out`.
