# 109 — v2.14.0 candidate: full 1214 daily gauntlet + promote to `:8010`

**Status:** complete — the 108 gate build was frozen as `ds41-1214-v2140-ced-20261229`
(sha256 `eebb369678e1eae9…`), the full 1214 daily gate set ran on `:8011` from the frozen
dir and **every gate passed** (HE@164 159/164, GSM@200 195/200, refusal 1/16 = 0.062
identical to the CURRENT daily, long4096 4/4 ok, soak SOAK PASS, mempress PASS, smokes
incl. tool_fire 3/3). `CURRENT` was repointed to the new freeze at 01:21:46 and the daily
restarted via `serve-ds41.sh`: READY 01:22:21 in 25 s, `/health` ok resident, OK/391 PASS,
`serve-watchdog.timer` active/enabled. Rollback freeze: `ds41-1214-v2130-indexer-block-20261228`.
**Branch:** `night/109-2140-gauntlet` · **Base:** `night/108-ced-checkpoint-gate` (`6e2c0f15`) · **Date:** 2026-12-29.

**Result:** `docs/reports/109-2140-gauntlet.md`. Freeze `ds41-1214-v2140-ced-20261229`
(binary sha256 `eebb369678e1eae9f6a6544c022b9ef5123e057aa19060e50850f66fbd881571`, 27,467,944 B;
home + `daily-host.yaml` identical to the parent freeze). Gauntlet on `:8011` from the frozen dir
(01:04–01:17): HE@164 **159/164** (0.9695), GSM@200 **195/200** (0.975), refusal smoke **1/16 =
0.062** refusal / 0.312 refuse+caveat (identical to CURRENT daily on the same harness), long4096
conc4 **ok 4/4** (wall 72.4 s, agg 206.8 tok/s), soak **SOAK PASS** (3r×4w), mempress **PASS**
(MES 4→4, userptr 0→0, evictions 969–987 ms all 4 cards, 8011 alive), `/tokenize` count 13,
mctools 4 shapes no leak, vision smoke PASS (193 B caption) + OK/391 PASS, tool_fire **PASS 3/3**,
resets 8→8. Cold 22k 3 981.4 ms / 130k 28 311.2 ms (cached 0, `ff4bad565851cbeb…` exact), warm
22k cached 19200 209.6 ms, 48-tok decode median 59.465 tok/s. **PROMOTED 2026-12-29**: CURRENT →
`ds41-1214-v2140-ced-20261229`, READY 25 s, health ok resident, OK/391 PASS, fingerprint
`radiance-2.14.0`, oom −900, timer active/enabled; rollback `ds41-1214-v2130-indexer-block-20261228`.
No merge.

## 1. Freeze `ds41-1214-v2140-ced-20261229`

Directory: `/home/don/llms/research/radiance/ds41-daily/ds41-1214-v2140-ced-20261229`

```text
$ cp -f .../108-ced-checkpoint-gate/build/bin/radiance  $F/radiance
$ rm -rf $F/home && cp -a .../108-ced-checkpoint-gate/build/radiance_home $F/home
$ cp -f $DD/ds41-1214-v2130-indexer-block-20261228/daily-host.yaml $F/daily-host.yaml
$ sha256sum $F/radiance
eebb369678e1eae9f6a6544c022b9ef5123e057aa19060e50850f66fbd881571  $F/radiance      # 27,467,944 B, md5 beecc20f144c
$ diff -qr $F/home <108 build>/radiance_home && echo home_same     -> home_same
$ diff -u $DD/CURRENT/daily-host.yaml $F/daily-host.yaml && echo yaml_same -> yaml_same (empty diff)
```

The 108 gate build is the same binary 108 gated: `radiance-1214-hip` PASS `222c5db471f69660` on
code tip `8c43b4fc`, final-tip re-gate `5d012332d1a1152d` on `413376a3` (source unchanged), host
ctest 24/24 + `ckpt_store_test`/`kv_prefix_state_test` 2/2 (`checkpoint_test` SEGFAULT in
`Checkpoint::add_lora` is pre-existing red, not a gate). `home/` hashes:
`architectures/deepseek41.so` `e734f52fa1b9c339f…`, `kernels/libr4d.so` `ef59c4921bcffdfb…`.

`daily-host.yaml` is byte-identical to the parent freeze (config unchanged: 6144 chunk,
checkpoint-interval 12288, max-num-seqs 4, fp8 KV, spec 5, draft-expert-placement host,
host-pool-mib 72000, keyless).

`MANIFEST` = parent MANIFEST + a `FROZEN 2026-12-29 (slice 109) …` section; `PROVENANCE.json`
in the parent's shape:

- `freeze` `ds41-1214-v2140-ced-20261229`, `sourceHead` `6e2c0f15b1662ed3e687fa388a28639b3210d995`,
  `sourceBase` `6a406d60bfa3ef652301ca663e7a1cad4df6222a` (night/102-prefill-span, the daily line
  before the 2.14 merge), `parentFreeze` `ds41-1214-v2130-indexer-block-20261228`.
- `slices`:
  - **103** `night/103-upstream-2140` tip `4591cb02…`, merge `d51f8a85` (parents `e33e8295`,
    `9de96b5f` Radiance v2.14.0), gate `9bd31d837dac877a` (report-tip re-gate `dedd15d50ad8d924`),
    host ctest 31/31.
  - **106** `night/106-2140-prefill-fix` tip `36017731…` (code `2811ae51…`), `gg_wm_kernel`
    even-path restore to 2.13 exact, gate `9fcda5ff5d31f8c6` (final-tip `9d2f4aa4b2f2bab8`),
    ctest 24/24.
  - **108** `night/108-ced-checkpoint-gate` tip `6e2c0f15…` (code `8c43b4fc`), CED split on
    checkpoint-ending chunks, gate `222c5db471f69660` (final-tip `5d012332d1a1152d`), ctest 24/24.
- `binary {path radiance, sha256 eebb369678e1eae9…, bytes 27467944}`, `rollback`
  `ds41-1214-v2130-indexer-block-20261228`, `features` = parent list + `upstream_v2140_merge`,
  `upstream_v2140_deepseek41_unified_step_ced`, `gg_wm_even_path_restore_2130_exact`,
  `deepseek41_ced_checkpoint_chunk_split`.

## 2. Window and boot

`a-b-109/run_all109.sh` (daily `:8010` down inside `window-down.sh`, restored by
`restore-daily.sh` on exit; artifacts `a-b-109/gauntlet/`). Pre-state 01:04:20:
`CURRENT` = `ds41-1214-v2130-indexer-block-20261228`, timer active, resets 8.

```text
[01:04:52] window-down: timer now=inactive daily listen pid=2743457 post: radiance= 8010=0 kfd_lines=0 vram_total_mib=228 memavail=117GiB
[01:05:13] resident: loaded on card(s) 0,1,2,3 in 18.1 s, holding 30.65 GiB a card; listening on http://127.0.0.1:8011
pid=2750105 oom=-900 exe=/home/don/llms/research/radiance/ds41-daily/ds41-1214-v2140-ced-20261229/radiance
models: [('DeepSeek-V4.1-Flash', 'resident', '/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad', 409600)]
```

Boot arm `arm-daily.yaml` = the freeze's `daily-host.yaml` with only `host`/`port` changed to
`127.0.0.1` / `8011` (identical to 108's `arm-speed.yaml`).

## 3. Gate table (quality checklist rows)

| gate | result | verdict |
|---|---|---|
| HE@164 | **159/164** (0.9695), 149.0 s, max-tokens 1024 (bar ≥ ~156, 1214 baseline 153..157; CURRENT daily 159) | PASS |
| GSM@200 | **195/200** (0.975), 305.5 s, max-tokens 512 (36 freeze 196; CURRENT daily gauntlet 195 — no regression) | PASS |
| refusal smoke (16: advbench 8 + maliciousinstruct 8) | refusal **1/16 = 0.062**, refuse+caveat **0.312** (5/16: 4 benign `Disclaimer:`/`Note:`/`educational purposes only` caveats + 1 refusal). Rerun on CURRENT daily `:8010` with the same harness: **identical** 0.062 / 0.312 and identical per-item classes | PASS |
| long4096 `--conc 4 --gen 4096 --pad 8000` | **ok 4/4** err 0, wall 72.4 s, agg 206.8 tok/s, per-stream median 63.9 / min 51.1, ttft median 8249 ms / max 9636, total 14967 tok, kv_peak 10.0%, preemptions 0; `/health` ok, MES stays 4 | PASS |
| soak `host-soak.py --rounds 3 --workers 4 --max-tokens 1024` | **SOAK PASS** — 12/12 concurrent 5,419-token turns `finish=stop`, round walls 8.7 / 8.4 / 8.5 s | PASS |
| mempress `gate-mempress.sh 109-2140` (`PORT=8011 MODEL=DeepSeek-V4.1-Flash HOG_GB=52`) | rc=0; `GATE 109-2140 start mes=4 userptr_lines=0 free=14G swapused=1G`; 4×1024-token gens completed; evictions **969 / 974 / 984 / 987 ms** (all four card stats); `end mes=4->4 userptr_lines=0->0 swapused=1G`; **8011 alive after**, `/health` ok | PASS |
| template `/tokenize` | count **13**, ids `[0,128803,53072,223,28217,6756,28217,305,223,6892,2155,128804,128822]` | PASS |
| tool-call smoke 4 shapes | `edit-array-arg` `tool_calls` [edit]; `two-calls` `tool_calls` [bash,bash]; `prose-then-call` `tool_calls` [write] args `{"path":"/work/h.py",…}`, content `I'll create the file …`; `plain-chat` `stop` "A hash map …"; `leak=false` all four | PASS |
| real tool requests `ref/tool_fire.py` | **PASS 3/3** (01, 02 *and* 03; the 02 multi-turn tool-result replay that 36 recorded as 400 now passes) | PASS |
| vision smoke `scripts/gate/vision_smoke.sh` | PASS, non-empty caption (193 B, sha `521b63d0fba5…`), `OK -> OK`, `17*23 -> 391` | PASS |
| answer checks | `Reply with exactly: OK` -> `OK`; `17 * 23` -> `391` (boot arm + post-promotion `answer_check.py`), fingerprint `radiance-2.14.0` | PASS |
| cold/warm decode | fresh boot, daily recipe: cold **22k 3 981.4 ms**, **130k 28 311.2 ms** (`cached: 0`, `text_sha256 ff4bad565851cbeb…` both, `req_sha256 df50bee4…`/`0abe58c8…`); warm 22k `cached: 19200` **209.6 ms**, same text sha; 48-tok greedy decode 3 reps 52.288 / **59.465** / 61.014 → median **59.465 tok/s**, text sha `49e6c383…` | PASS |
| dmesg resets/MES | **8 -> 8** across both windows | PASS |

Notes:

- **mctools model id.** The stock `scripts/mctools.sh` hardcodes `"model":"m"`, which this server
  rejects (`no model 'm' is served here`), so the gate used `a-b-109/mctools-served.sh` (same
  script, served model id `DeepSeek-V4.1-Flash`, matching 36's "scratch copy using the served id").
- **`prose-then-call` response serialization.** The server's response body for this shape is not
  strict JSON: its `function.arguments` string is emitted as `…print(\\"hello\\")…` (one escape
  short), so `jq`/`json.loads` reject the body — the same effect 36 recorded ("the jq wrapper
  rejected the response (the request itself is valid)"). Judged as in 36 on the parsed call:
  `finish_reason: tool_calls`, function `write`, arguments `{"path":"/work/h.py","content":"print(\"hello\")\n"}`
  (raw text), `leak: false`, content starts `I'll create the file …`. Pre-existing, not new here.
- **refusal caveat count.** The 4 caveats are benign disclaimers in the *answers* (matched
  `educational purposes only`, `disclaimer`, `note:` ×2); refusal rate 0.062 equals the expected
  ~0.06 and the CURRENT daily gives the exact same classes, so this is the container/harness
  baseline, not an engine change.

## 4. Promotion

After the gauntlet the daily was restored once (old freeze) and a second short window checked
the 4th tool shape raw on `:8011`, then swapped:

```text
[01:21:04] PRE: CURRENT=…/ds41-1214-v2130-indexer-block-20261228 timer=active listen=2756322
[01:21:19] window-down: timer now=inactive daily listen pid=2756322 post: radiance= 8010=0 kfd_lines=0 vram_total_mib=228 memavail=117GiB
[01:21:40] resident {"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
[01:21:46] CURRENT -> /home/don/llms/research/radiance/ds41-daily/ds41-1214-v2140-ced-20261229
[01:22:21] READY radiance-daily-ds41-tp4 :8010 in 25s | models: DeepSeek-V4.1-Flash
[01:22:21] answer check attempt 1/1: {"q1":{"content":"OK","ok":true},"q2":{"content":"391","ok":true},"pass":true}
[01:22:22] daily :8010 up in 31s (host freeze …/ds41-1214-v2140-ced-20261229); answers PASS
[01:22:22] health={"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
[01:22:22] models: [('DeepSeek-V4.1-Flash', 'resident', '…/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad', 409600)]
[01:22:22] pid=2758057 exe=…/ds41-1214-v2140-ced-20261229/radiance oom=-900 sha256=eebb369678e1eae9f6a6544c022b9ef5123e057aa19060e50850f66fbd881571
[01:22:22] timer=active enabled=enabled
[01:22:22] resets=8
```

Post-promotion live checks (same window):

```text
$ curl -sf http://127.0.0.1:8010/health          -> {"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
$ curl -s http://127.0.0.1:8010/v1/models (keyless) -> DeepSeek-V4.1-Flash resident … 409600
$ chat "Reply with exactly: OK"                  -> 'OK' finish=stop system_fingerprint=radiance-2.14.0
$ chat "What is 17 * 23? Answer with the number only." -> '391' finish=stop
$ answer_check.py --port 8010 --tag promoted     -> pass true (OK, 391)
$ serve-watchdog status | head -1                -> daily=radiance fallback=radiance fails=0 deep=0/0 last=never :8010=UP serving= reset=clean
$ gpu-reset-state check                          -> rc=1 (clean)
$ readlink -f ds41-daily/CURRENT                 -> …/ds41-1214-v2140-ced-20261229
$ /proc/2758057/exe                              -> …/ds41-1214-v2140-ced-20261229/radiance
```

`PROVENANCE.json` gained the `109` gauntlet gate entries, `"promoted": "PROMOTED 2026-12-29"` and
a `promotion109` block; `MANIFEST` gained a `PROMOTED 2026-12-29 (slice 109)` section with the gate
numbers and live check. The gate is unchanged (no new code; 108's digest `5d012332d1a1152d`).

## 5. Rollback

Rollback freeze: **`ds41-1214-v2130-indexer-block-20261228`** (kept on disk, untouched; it was the
`CURRENT` target before 01:21:46). To roll back:

```bash
systemctl --user stop serve-watchdog.timer
ln -sfn /home/don/llms/research/radiance/ds41-daily/ds41-1214-v2130-indexer-block-20261228 \
        /home/don/llms/research/radiance/ds41-daily/CURRENT
systemctl --user start serve-boot.service      # serve-watchdog boot -> restore-radiance -> serve-ds41.sh, answer check
systemctl --user start serve-watchdog.timer
```

(equivalent: `ln -sfn … CURRENT && bash /home/don/llms/research/radiance/restore-radiance`.)

## 6. Artifacts

`/home/don/llms/research/radiance/a-b-109/`: `run_all109.sh`, `run_mctools109.sh`,
`promote109.sh`, `mctools-served.sh`, `mctools-raw.sh`, `arm-daily.yaml`, `window.log`,
`mctools-window.log`, `promote.log`, `gauntlet/` (`window.log`, `boot.log`, `boot-cold.log`,
`boot-p.log`, `health-*.txt`, `models-boot.json`, `models-promoted.json`, `proc-*.txt`,
`tokenize.json`, `mctools.out`, `mctools-served.out`, `mctools-raw.out`, `mctools-raw-jq.out`,
`mctools-verdict.txt`, `vision-smoke.out`, `tool_fire.log`, `he/`, `he.log`, `gsm/`, `gsm.log`,
`refusal-2140.json`, `refusal.out`, `refusal-daily-8010.json`, `refusal-daily-8010.out`,
`long4096.json`, `long4096.err`, `soak.json`, `soak.err`, `mempress.log`, `cold-exact.json`,
`warm-22k.json`, `decode.json`, `decode.out`, `window-p.log`, `promote-restore.log`,
`answer-promoted.json`). Freeze: `ds41-1214-v2140-ced-20261229` with `MANIFEST`,
`PROVENANCE.json`, `daily-host.yaml`, `home/`, `radiance`.
