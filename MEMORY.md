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

## Dead ends


## Gotchas

- 2026-12-13 · slice-14 window · the 2.7 freeze takes ~270 s to drain on SIGTERM and needs the down.sh SIGKILL fallback; the 2.9 build drains at once. The 2.9 spare YAML must drop `prefill-staging` (not a 2.9 key); everything else is the daily's `daily-host.yaml` with `port: 8011`.
- 2026-12-14 · harbor-abl · 32-1214-encoding-parity · the 1214 template's `1 <= reasoning_effort <= 100` hits a vendored Jinja chain-comparison failure ("Unknown operator <= between Boolean and Integer"), so integer reasoning-effort vectors are not usable; parity cases use the `low`/`high`/`max` aliases.
- 2026-12-14 · harbor-abl · 33b-1214-convert-gpu · the conversion journal fingerprint binds the exact output path string: resuming the partial `.rad.part` needs `-o ...rad.part --resume` (passing `.rad` looks for `.rad.journal` and fails); the tool unlinks the journal on seal, then rename `.part` to `.rad`. The slice 33 journal also binds the scratch `1214-engram-tables.safetensors` (2-D `[2,4]`/`[2,24]` tables), not the canonical 1-D `native/engram-tables.safetensors`; do not swap them during a resume.
- 2026-12-14 · harbor-abl · 34-1214-stock-spare · `scripts/mctools.sh` hardcodes `"model":"m"`, which this Radiance build rejects with `no model 'm' is served here`; use a scratch copy with `DeepSeek-V4.1-Flash` for the four-shape tool smoke or every `finish_reason` is null and content empty. Spare boots via `systemd-run --user` (without `serve-ds41.sh`'s UV/prlimit wrapper) log a cards-differ warning and `RLIMIT_MEMLOCK is 8.00 MiB`; harmless here because `ngram-placement: disk` and the daily sets UV offsets on restore.

## Open questions
