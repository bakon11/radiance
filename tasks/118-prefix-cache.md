# 118 — prefix cache: why `cache 0` on long prompts (priority)

**Status:** done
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

**Result:** three causes, two fixed. (1) `checkpoint-interval: 12288` is coarser than the
turns Hermes sends: `prefix-resume: nearest` can only resume at a committed checkpoint and a
prompt under 12,288 tokens — or a prefill a 30 s abort kills before the first boundary — has
none. Engine evidence on `:8020`: `admit 3: prefix hit of 8388 tokens reuses nothing -- no
snapshot at or below it` (grown A2), `admit 5: prefix hit of 6144 tokens reuses nothing`
(resend of an aborted 15,482-token B). Set `checkpoint-interval: 6144` (one chunk) →
A2 cache 0 → **8368**, B2 cache 0 → **6144** (17.13 → 2.26 s and 42.02 → 32.52 s on the same
loaded serve). (2) The `(cache N)` the log prints (and usage/timings) was 0 for every
request aborted before its first token: `timings_of` skipped `cache_n` when
`t_first_token_ns() < 0` and `n_cached()` is only set when the prompt fully places
(`set_prompt_stats`). `Sink::cached_tokens()` falls back to `progress_cached()` and is counted
before the gate → the replay's 3 s abort of a grown prompt logs `prompt=23431 (cache 8384)
gen=0 ttft=- finish=abort`; every `(cache 0)` line in the morning log was such an abort.
(3) Mac-only: once per boot the expert-slab KV loan (`engine.cpp` `drop_clean`) drops
resident cache entries above the loan mark (`kv_dropped_tokens{from=vram,why=reserve} 10602`
= 5301 entries, `0 entries and 3 snapshot(s) nothing could hit given up`); A3 hit only 10
tokens after that drop, A4 then hit **8384** again. Outputs unchanged (A ok, A2 done, B2 ok,
A3 again both runs; 5/6 battery rows byte-identical to the Dec 22 golden, `doc` wording drift
as 117/112). `rad_suite_server` 591516 checks / 472 cases, `rad_suite_sched` 568993 / 443;
auto checkpoint slots 36 → 40 (227.96 → 253.28 MiB pinned host). Gate `a95d591c31b346f4` PASS on `473f6669` (final tip re-gated);
report `docs/reports/118-prefix-cache.md`; branch `night/118-prefix-cache`; no merge.
