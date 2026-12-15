# MEMORY — why, not what

Committed on purpose. The git log says what changed; this says why the other option was rejected, what was already
tried, and which trap this environment hides.

**Append-only.** Add lines. Never rewrite or delete one — a memory that can be edited to fit today's story is worse
than no memory, and the run fails when a line disappears.

Sections: **Decisions** (chosen, with the reason), **Dead ends** (tried, failed, do not retry), **Gotchas**
(environment traps), **Open questions** (unresolved, for a human).


## Decisions
- 2026-12-13 · harbor-agent · 10-rebase-29 · gate 2047f04452671d3b · passed
- 2026-12-13 · harbor-agent · 13-heat-29 · gate f8c245c18a18de18 · passed

- 2026-12-13 · 14-ab-promote-29 · the 2.7 heat policy is not the lever for 2.9's warm 100k-prose gap: 50.52 vs the 2.7 daily's 51.29 tok/s (2.9 pre-heat 50.66/50.20, slice 12). 2.9 stays unpromoted; the next lever is the per-decode-step tiering, not the placement policy.

- 2026-12-13 · harbor-agent · 14-ab-promote-29 · gate a3776ac66987c1d1 · passed
- 2026-12-13 · harbor-agent · 14-ab-promote-29 · gate e0593c7afbfbf77b · passed
- 2026-12-14 · harbor-abl · 31b-1214-encoding-fixes · gate 38908b84952b3e40 · passed
- 2026-12-15 · harbor-abl · 32-1214-encoding-parity · gate 74c4b819e5e92065 · passed
- 2026-12-14 · harbor-abl · 34-1214-stock-spare · stock 1214 boots on the slice build with its baked template (17134 B, [1214 contract]), embedded vision and no sidecar; HE 155/164 and GSM 196/200 pass the ±2 bar, cold 73.28/59.35 s, prose warm 53.39 tok/s matches 2.9 (53.19), code warm 49.05 vs 55.79 is prompt-lookup acceptance on 1214's different code output (2/36 drafts vs 40/84), not decode-step speed; no promotion, daily restored to ds41-29hybrid-20261214.
- 2026-12-15 · harbor-abl · 34-1214-stock-spare · gate 5d9f3f68bd844810 · passed
- 2026-12-15 · harbor-abl · 35-1214-uncensored-build · gate b9cc2122c199ca37 · passed
- 2026-12-15 · harbor-abl · 36-1214-daily-promote · promoted uncensored 1214 freeze ds41-1214-uncensored-20261215 to :8010, rollback ds41-29hybrid-20261214; gates on :8011: HE 156/164 (stock 1214 155, 2.9 160; judged on the 1214 baseline used in 34/35), GSM 196/200 (2.9 194), long4096 4/4, host soak PASS, mempress PASS (evicted 808-817 ms, MES 2->2), cold 73.44/59.17 s, warm 10-rep median code 48.74 / prose 53.08 tok/s, refusal 0.062, 25k prefill 3385 tok/s after promotion; tool_fire 02 tool-result replay is a known 400 follow-up.
- 2026-12-15 · harbor-abl · 36-1214-daily-promote · gate 514a86f26f3686b7 · passed
- 2026-12-15 · harbor-abl · 36-1214-daily-promote · gate 4e93429c0a36c63e · passed
- 2026-12-15 · harbor-abl · 38-1214-tool-result-replay · shape_v41 now parses replayed OpenAI `tool_calls[].function.arguments` JSON strings into objects with the same bounds/wording as `bad_arguments`/`func_args_not_string` before the 1214 template runs (non-v41 2.9 path untouched); spare `:8011` tool_fire 3/3, 02 stream and non-stream 200 with the expected `labbox`/Ubuntu 26.04 answer; daily `ds41-1214-uncensored-20261215` restored on `:8010` with watchdog active, CURRENT unchanged; the frozen daily binary still carries the old unpatched build (no freeze refresh in this slice).
- 2026-12-15 · harbor-abl · 38-1214-tool-result-replay · gate 116817d22253fe7a · passed
- 2026-12-15 · harbor-abl · 38-1214-tool-result-replay · gate 9e65effb040290ae · passed
- 2026-12-15 · harbor-abl · 37-unsloth-dynamic-allocation · UD-IQ2_XXS dynamic allocation converted from the official 1214 source to `/home/don/llms/models-rad/deepseek/iq2/ds41-1214-ud-iq2xxs.rad` (312,218,279,936 B, 290.68 GiB weights, +25.39 GiB / +0.2858 bits-per-param vs stock) with `data/recipes/ds41-1214-unsloth-ud-iq2xxs.recipe` (1326 rules; +40 explicit `glm_router.correction_vl` casts, 583 changed, 0 removed; Unsloth `iq2_xs->iq2_xxs`, `iq2_s/q2_K->iq3_xxs`, `mxfp4->iq4_nl`, Engram-table q5_K->iq4_nl; no recipe-parser change needed). HE 161/164 (stock 155, uncensored daily 156), GSM 194/200 (stock/uncensored 196) — HE +6, GSM -2 within the ±2 bar; **future daily candidate**, `CURRENT` unchanged and daily `ds41-1214-uncensored-20261215` restored on `:8010` with watchdog active. The GGUF-header map reader and recipe generator are in `scripts/`; both Unsloth maps were read with 6.1 MB of range reads from 300-335 GB releases.
- 2026-12-15 · harbor-abl · 37-unsloth-dynamic-allocation · gate 0915ba310f94f9ca · passed
- 2026-12-15 · harbor-abl · 39-1214-broader-accuracy · agentic gate (full 10-task set, max-turns 12, thinking off) on spare `:8011` with worktree build `417de3ea`: stock 10/10 (72 turns, 140.5 s), uncensored daily 9/10 (only failure `rolling-contract` hidden iterator assertion), UD-IQ2_XXS 10/10 (71 turns, 228.3 s). Standard quick suite: quality 5/7, 6/7, 5/7 (json_schema fails on all at 128-token cap; bat_ball fails on stock/UD at 32-token cap), coding 4/4, 3/4, 3/4, tools 3/3 all, mean_open_tg 61.71/61.70/40.52 (UD logged `weights-from-disk: 5.74 GiB` a rank). KLD refs `ref-ds-iq2xxs` (2026-11-13) and `ref-ds-iq2xxs-daily-vision` (2026-11-21) are 1017-era with no same-model higher-precision 1214 anchor, so no 1214 KLD score; the 98–99% retention claim is unsupported at this 10-task resolution (one task = 10 pp), parity is measured (10/10 vs 9/10 vs 10/10). Daily restored on `:8010`, watchdog active, `CURRENT` unchanged.
- 2026-12-15 · harbor-abl · 39-1214-broader-accuracy · gate 4973a9d96b2acad2 · passed
- 2026-12-15 · harbor-abl · 40-1214-rolling-contract · slice 39's uncensored `rolling-contract` miss is a deterministic benchmark-fixture false negative, not an uncensored LoRA cost: hidden `test_accepts_iterator` asserts `rolling_max(iter([1,5,2,6]),2) == [5,6]` but the visible contract (and initial SLOW) makes it `[5,5,6]`. Uncensored 3/3 produced byte-identical responses/final `stats.py` (which passes all visible and all other hidden tests and streams iterators with `enumerate(values)`), stopping at turn 8 so hidden grading ran; stock solved only because it used all 12 turns and `aagent.py`'s max-turns return path skips hidden tests, while its byte-identical-shaped solution also returns `[5,5,6]` and fails the same hidden assertion independently. Fix the fixture (expect `[5,5,6]` or use a 3-value input for `[5,6]`) and re-run before ranking uncensored vs stock; no retrain/merge experiment is justified. Daily `ds41-1214-uncensored-toolfix-20261215` restored on :8010, watchdog active, CURRENT unchanged.
- 2026-12-15 · harbor-abl · 40-1214-rolling-contract · gate 73298ef81dbad5ab · passed

## Dead ends


## Gotchas

- 2026-12-13 · slice-14 window · the 2.7 freeze takes ~270 s to drain on SIGTERM and needs the down.sh SIGKILL fallback; the 2.9 build drains at once. The 2.9 spare YAML must drop `prefill-staging` (not a 2.9 key); everything else is the daily's `daily-host.yaml` with `port: 8011`.
- 2026-12-14 · harbor-abl · 32-1214-encoding-parity · the 1214 template's `1 <= reasoning_effort <= 100` hits a vendored Jinja chain-comparison failure ("Unknown operator <= between Boolean and Integer"), so integer reasoning-effort vectors are not usable; parity cases use the `low`/`high`/`max` aliases.
- 2026-12-14 · harbor-abl · 33b-1214-convert-gpu · the conversion journal fingerprint binds the exact output path string: resuming the partial `.rad.part` needs `-o ...rad.part --resume` (passing `.rad` looks for `.rad.journal` and fails); the tool unlinks the journal on seal, then rename `.part` to `.rad`. The slice 33 journal also binds the scratch `1214-engram-tables.safetensors` (2-D `[2,4]`/`[2,24]` tables), not the canonical 1-D `native/engram-tables.safetensors`; do not swap them during a resume.
- 2026-12-14 · harbor-abl · 34-1214-stock-spare · `scripts/mctools.sh` hardcodes `"model":"m"`, which this Radiance build rejects with `no model 'm' is served here`; use a scratch copy with `DeepSeek-V4.1-Flash` for the four-shape tool smoke or every `finish_reason` is null and content empty. Spare boots via `systemd-run --user` (without `serve-ds41.sh`'s UV/prlimit wrapper) log a cards-differ warning and `RLIMIT_MEMLOCK is 8.00 MiB`; harmless here because `ngram-placement: disk` and the daily sets UV offsets on restore.
- 2026-12-15 · harbor-abl · 36-1214-daily-promote · the 1214 chat contract's render_v41 sends OpenAI `tool_calls[].function.arguments` JSON strings straight to the 1214 template (which raises `Tool call arguments must be a dict, not a JSON string` at line 250), so a replayed tool call (`real/tool_requests/02_tool_results_stream.json`) returns 400 while single-turn tool calls pass; 2.9 daily's non-v41 path runs `func_args_not_string` and scores tool_fire 3/3. Fix: parse `fn.arguments` JSON strings to objects in `shape_v41` before `direct_apply`.
- 2026-12-15 · harbor-abl · 37-unsloth-dynamic-allocation · `/home/don/llms/models` is a separate 1.9T nvme0 mount that was 99% full (20 GiB free); put new ~291 GiB `.rad` containers on the `/home` nvme1 filesystem (`/home/don/llms/models-rad/...`, 415 GiB free), not under `models/rad`. Unsloth's published DeepSeek-V4.1-Flash-1214 GGUFs carry only the 40 trunk `blk.0..39` layers (no mtp/blk.40-42 or DSpark tensors), so those recipe rules must be copied from the base recipe; Radiance's GGUF-block kernels read only q8_0/q5_K/q6_K/iq4_nl/iq2_xxs/iq1_s/iq3_xxs, so Unsloth iq2_xs/iq2_s/q2_K/iq3_s/mxfp4 and the q5_K Engram table need documented fallbacks.
- 2026-12-15 · harbor-abl · 37-unsloth-dynamic-allocation · GGUF split shard 1 can be a whole-file metadata block (5,782,365 B, 0 tensors, full tokenizer KV) and still is not weight data; every weight shard's tensor-info header fits in one 64 KiB range read. A full UD-IQ2_XXS header parse took 11 requests / 6.1 MB against 300.5 GB of shards.
- 2026-12-15 · harbor-abl · 39-1214-broader-accuracy · `aagent.py` runs each episode's pytest with `sys.executable -m pytest`; invoke it with `~/llms/research/llm_benchmarks/.venv/bin/python` (pytest 9.2.0). The Hermes/system python has no pytest, so the `run_tests` tool returns `No module named pytest`, every episode burns all 12 turns, and the arm scores 0/10 looking like a model failure.
- 2026-12-15 · harbor-abl · 40-1214-rolling-contract · `aagent.py` grades `hidden_files` only on the `if not calls:` stop path (lines 242-259); its max-turns return path (lines 269-271) sets `solved = visible pytest rc == 0` and leaves `hidden_ok=None`, so a model that runs out the turn budget can "pass" a task whose solution fails hidden tests. Check `hidden_ok`/`turns` before comparing arms, and run the hidden suite independently on the final repo.

## Open questions
