# 118 — prefix cache: why `cache 0` on long prompts (priority)

**Status:** ready
**Size:** S–M · **Base:** `mac/metal` @ `b1136437` · **Branch:** `night/118-prefix-cache`
**Mac flag:** host-only until `/home/don/.hermes/cache/scratch/mac_free_117` exists.
**Deadline: report + push by 13:30 CST.**

## What

The daily `:8000` log (2026-12-24, 08:35–09:36) shows prefix reuse failing on exactly the
prompts that need it:

- `prompt=22610 (cache 0)` ×4, `prompt=275289 (cache 0)` ×2, `prompt=275297 (cache 0)` —
  every Hermes turn re-prefills the whole transcript (~275k tok ≈ 5 min at 900 tok/s).
- One hit did work: `prompt=27720 (cache 24272)` → ttft 7.45 s.
- Several requests were aborted by the client after 30 s (ttft never came).

Config: `prefix-resume: nearest`, `checkpoint-interval: 12288`, `max-num-seqs: 4`,
`prefix-resume` in `deploy/mac/mac-daily.yaml`.

## How

1. Read the prefix-cache / checkpoint code (search `prefix-resume`, `checkpoint-interval`,
   `cache` in `core/`) and the log lines around the hits/misses — find why a grown prompt
   (same transcript + more) misses: checkpoints only at 12288 boundaries? only saved when a
   request **finishes** (aborts save nothing)? nearest-needs exact block? cap on stored
   checkpoints? per-seq?
2. Reproduce cheaply on `:8020`: two sequential chats sharing a prefix (e.g. ~8–12k tok prompt
   A, then A + one more message) → look at `cache N` in the log. Try an aborted request in
   between.
3. Fix what you find (code or config), prove with the replay (cache > 0 on the grown prompt),
   report the rule.
4. Report `docs/reports/118-prefix-cache.md` + Result + `MEMORY.md`; gate final commit; push
   fork `night/118-prefix-cache`; **no merge**.

## Acceptance

- A written cause (with the exact code/log evidence) for `cache 0` on grown prompts; if a fix
  exists, replay showing cache > 0 and unchanged outputs; gate PASS; no regression.

## Constraints

- Mac ssh as usual; `:8020` only, killed after; `:8000` daily is Radiance **without API key** —
  leave it alone; TF parked (no `kill -CONT`); AMD `:8010` untouched; gate env as 103; codeberg
  504 → retry push.
- Long-context test prompts: build from a repeated text, keep the serve's qpre=maxq=0 for timing.
