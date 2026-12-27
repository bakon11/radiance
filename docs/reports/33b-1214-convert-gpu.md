# 33b — 1214 conversion on GPU (resume partial)

**Branch:** `night/33b-1214-convert-gpu` (base `night/33-1214-convert-ready`)
**Status:** complete — `rad-convert` exit 0, final container verified, daily restored.

## Preconditions

- Partial left by slice 33: `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad.part`
  (apparent size 284,954,742,784 B = 266G, 42G allocated) plus `.rad.part.journal` with 4 DONE
  large weights: `dspark.fc.weight`, `dspark.markov_w1.weight`, `dspark.markov_w2.weight`,
  `output.weight`.
- The 2.9 hybrid daily was already down, `serve-watchdog.timer` was inactive, no `radiance`
  process or `/dev/kfd` holder was present, and all four R9700 (`gfx1201`) cards were free
  (~60 MiB VRAM used each).
- Source: `/home/don/.hermes/profiles/harbor-abl/cache/scratch/1214-src-padded` (48/48 shard
  entries: local 142 MiB `model-00001` plus symlinks to release shards 00002–00048; config,
  tokenizer and template from the 1214 release).
- Inputs (same paths slice 33 used):
  - `--home` `/home/don/llms/research/radiance-r25m/build/radiance_home`
  - `--add` `/home/don/.hermes/profiles/harbor-abl/cache/scratch/1214-engram-tables.safetensors`
    (sha256 `de8682053f5484a720b2b6aeaa67273cd5f3f1754ab88ab35133642a31370c34`; the 1214
    Engram tables, whose arrays are 2-D `[2,4]`/`[2,24]`, unlike the canonical
    `native/engram-tables.safetensors` with 1-D `[8]`/`[48]`)
  - `--recipe` `/home/don/llms/research/radiance/deepseek-v41/native/ds41-iq2xxs-iq3xxs36-39.recipe`
  - `--imatrix` `/home/don/llms/research/radiance/deepseek-v41/native/ds41-imatrix-native.gguf`
  - `--sources` `/home/don/llms/research/radiance/deepseek-v41/native/full-native-sources.jsonl`
  - `--arch deepseek41`

## Exact `rad-convert` command

Run in tmux session `radconvert1214` with stdout+stderr to `/tmp/rad-convert-1214-gpu.log`;
exit status stored in `/tmp/rad-convert-1214-gpu.exit`. No `--cpu`, no `--no-resume`, explicitly
`--resume`, all four cards via `--gpus 0,1,2,3`:

```bash
/home/don/llms/research/radiance-r25m/build/bin/rad-convert \
  /home/don/.hermes/profiles/harbor-abl/cache/scratch/1214-src-padded \
  --home /home/don/llms/research/radiance-r25m/build/radiance_home \
  --add /home/don/.hermes/profiles/harbor-abl/cache/scratch/1214-engram-tables.safetensors \
  --recipe /home/don/llms/research/radiance/deepseek-v41/native/ds41-iq2xxs-iq3xxs36-39.recipe \
  --imatrix /home/don/llms/research/radiance/deepseek-v41/native/ds41-imatrix-native.gguf \
  --sources /home/don/llms/research/radiance/deepseek-v41/native/full-native-sources.jsonl \
  --arch deepseek41 \
  --gpus 0,1,2,3 \
  --resume \
  -o /home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad.part
```

The output argument stays `.rad.part` on purpose: the journal is `<out>.journal`, its header
records the exact `<out>` string, and the journal fingerprint includes it. Slice 33's journal is
`ds41-1214-iq2xxs-iq3xxs36-39.rad.part.journal` for the `.rad.part` output, so passing `-o ...rad`
would look for `.rad.journal` and fail `--resume`. After exit 0 the tool unlinked the journal and
we renamed the sealed file:

```text
mv -n ds41-1214-iq2xxs-iq3xxs36-39.rad.part ds41-1214-iq2xxs-iq3xxs36-39.rad
```

## Run, `--resume` behavior and exit status

Start of log:

```text
I device: AQL backend, 4 device(s) [0:gfx1201 1:gfx1201 2:gfx1201 3:gfx1201]
I plan     33010 weight(s): 31926 quantised by the recipe, 1084 kept as the checkpoint holds them
I --sources: 33010 weight(s) written to /home/don/llms/research/radiance/deepseek-v41/native/full-native-sources.jsonl
I resume   4 large weight(s) kept from the journal, the rest written
```

The resume kept the 4 journaled large weights and re-quantised everything else; every progress
line carried `4 resumed`. GPU quantisation was accepted and ran on all four cards; it was not
refused and there was no CPU fallback.

Finish of log and log tail:

```text
rad-convert: progress 30900/30900 large weights complete, 4 resumed, 2972s
I weights  33010 written in 2972 s: 2110 a thread each, 30900 across every thread
I finish   0 s
I wrote /home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad.part: 33010 weight(s), 265.27 GiB of weights, 129280 vocab token(s)
I quantisation error, relative Frobenius norm (imatrix-weighted where the imatrix covers the weight):
... (per-recipe-rule error summary and worst-20 list) ...
I     3.580e-01  (3.526e-01 weighted)  blk.18.ffn_down_exps.161.weight                      affine:codes=u8[1x8],grid=u8{256x8},signs=u1[1x1],scale=u5[1x32],scale.1=f16[1x256],scale.2=f32[*x*]
EXIT:0
EXIT:0
```

Exit status: **0** (`/tmp/rad-convert-1214-gpu.exit` contains `0`; the two `EXIT:0` lines are from
the run script and its launcher each appending it). Launched 20:14:49 CST, final file mtime
21:04:24 CST; `rad-convert` reports weights written in 2972 s. The journal was unlinked on seal
(no `.journal` remains).

## Output verification

- Path: `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad`
- Size: **284,954,742,784 bytes** (265.38 GiB; `ls -lh` 266G)
- SHA256: `a1484898bda1c6a609ef288377922fdf9fdaf729fd904264de2537a93e2aae55`

`rad-info` on the final file:

```text
$ /home/don/llms/research/radiance-r25m/build/bin/rad-info ds41-1214-iq2xxs-iq3xxs36-39.rad
  format        RAD2, 265.38 GiB, little-endian
  architecture  deepseek41
  model         deepseek41
  created by    rad-convert Dec 13 2026 from scratch/1214-src-padded
  section          offset        bytes    count
  metadata       2573080     3.80 KiB      162
  directory      2576968     4.28 MiB    33010
  planes         7066328     2.88 MiB   188794
  vocab         10093280     2.08 MiB        -
  profile       12279016   960.00 KiB    61440
  data          14680064   265.37 GiB    33010
  n_layers 40, n_vocab 129280, n_expert 384, n_expert_used 6
weight directory (33010 entries, grouped by layer and movement unit)
expert profile (61440 entries, from the imatrix's activation counts)
```

Counts match the 1017 daily container (`ds41-iq2xxs-iq3xxs36-39-abl075-vision.rad`):
33010 directory entries, 188794 planes, 265.38 GiB, 40 layers, 384 experts, 129280 vocab.

`rad-info -v`:

```text
$ /home/don/llms/research/radiance-r25m/build/bin/rad-info -v \
    /home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad > /tmp/rad-info-1214-v.txt
exit 0; 222,748 lines, 19,636,315 bytes; stderr empty
```

`rad-info --components`:

```text
trunk        256.21 GiB  affine:codes=u8[1x8],grid=u8{256x8},signs=u1[1x1],scale=u5[1x32],scale.1=f16[1x256],scale.2=f32[*x*] servable: yes
engram       246.74 MiB  i6*i8[1x16]*f16[1x256]       servable: yes
drafter        7.92 GiB  MXFP4                        servable: no
vision       925.58 MiB  bf16                         servable: yes
```

(The embedded 7.92 GiB MXFP4 drafter is `servable: no`, same as the stock 1017 container.)

Hashes recorded for this run:

| Artifact | SHA256 |
|---|---|
| final `.rad` | `a1484898bda1c6a609ef288377922fdf9fdaf729fd904264de2537a93e2aae55` |
| `build/bin/rad-convert` | `9e0e4ee4e3f921b650c208e744363f62d8f93c1412f51cb2ad7b0c36e850707a` (`md5 c9366f0ce33236244e8d3a7eef45f386`) |
| `build/bin/rad-info` | `c328e73af195ee0d017c57ca1f49260690875b892a82f0edf511571f49205185` |
| `1214-engram-tables.safetensors` | `de8682053f5484a720b2b6aeaa67273cd5f3f1754ab88ab35133642a31370c34` |
| `ds41-iq2xxs-iq3xxs36-39.recipe` | `394ef47bbebf9fe4c6c5f409c58f01004b115d7fa6761935748767ab35ffc2bb` |
| `ds41-imatrix-native.gguf` | `d2b198148ccb012d97d618f9f1f1364b2a730cc989990ef1cf220a8c58c5f15b` |
| `full-native-sources.jsonl` | `2900956f6e61a6d7483f9954e5992b2764fa851d2196347de8e14f4fd50efec4` |

## Daily restore and health

`timeout 280 bash /home/don/llms/research/radiance/restore-radiance` exited 0:

```text
[21:08:21] radiance-daily-ds41-tp4: ds41-29hybrid-20261214 (3e1368c86deb) TP4 GPUS=54ab7143b6e8fce6,6eeeb7d312563aca,c8aace5994f2b77e,5655445200e163c6 -> ROCR 2,3,1,0 len=409600 nbt=4096 seqs=4 pool=12288MiB spec=5 kv=fp8 | avail 96G
READY 21:08:51 radiance-daily-ds41-tp4 :8010 in 25s | models: DeepSeek-V4.1-Flash
[21:08:52] answer check attempt 1/1: {"tag": "attempt1", "model": "DeepSeek-V4.1-Flash", "q1": {"content": "OK", "reasoning": "", "finish": "stop", "ok": true}, "q2": {"content": "391", "reasoning": "", "finish": "stop", "ok": true}, "pass": true}
[21:08:52] daily :8010 up in 31s (host freeze /home/don/llms/research/radiance/ds41-daily/ds41-29hybrid-20261214); answers PASS (...); mes=2
```

Then `systemctl --user start serve-watchdog.timer` and verification:

```text
TIMER=active ENABLED=enabled
CURRENT=/home/don/llms/research/radiance/ds41-daily/ds41-29hybrid-20261214
$ curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
$ /home/don/llms/scripts/vllm/serve-watchdog status
daily=radiance fallback=radiance fails=0 deep=0/0 last=never :8010=UP ... reset=clean
```

The watchdog tick at 21:10:59 ran with the daily healthy; at 21:11:36 the timer was still
`active`, `CURRENT` unchanged, and `/health` still returned ok. No promotion and no `CURRENT`
change.
