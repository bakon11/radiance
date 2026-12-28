# 178 — prefill chunk 12288 by config: `max-num-batched-tokens: 12288` + `prefill-span: 2` (MET)

**Branch:** `night/178-prefill-chunk` · **Base:** `main` @ `9fe7dcda` (rc5 + 177 map) · **Config only**
(`deploy/mac/mac-daily.yaml`; no engine/MSL source change).

**Result (MET — config-only):** the Mac daily config now ships `max-num-batched-tokens: 12288` +
`prefill-span: 2` with `checkpoint-interval: 6144` kept. Same quiet `:8020` method as 177, same
build, fresh prompts (`cache_n 0`), greedy 4, unprofiled, 3 reps per depth: **8k 3 233 / 32k 3 419 /
64k 3 366 tok/s** (mean; base 2 638 / 2 962 / 2 806 → **+22.6 % / +15.5 % / +20.0 %**; prompt_ms
medians 2 452 / 9 370 / 19 021 ms vs bar ≤ 10 703 / ≤ 21 396). **Bar PASS at both 32k and 64k,
8k better.** No scheduler hitch seen (all 9 prefill reps + probes + smoke clean, no OOM/spill;
arena 3.77 → 6.93 GiB as 177 measured). Spec-OFF greedy exactness **identical** old vs new
(doc `60676ab8`, ~8k `9953b2dc`); spec-ON greedy-4 near-tie drift documented below. Decode probe
unchanged (md5 `53010bc8` ×3 both arms; step 43.6/44.4/44.4 → 43.6/44.3/44.3 ms, tok/step equal).
Smoke: 4 docs coherent + image `Red`. Gate PASS `f5989b1a5e65b009` on `d4bed2ba`.

## 1. Change (`deploy/mac/mac-daily.yaml`)

```diff
-    max-num-batched-tokens: 6144
+    max-num-batched-tokens: 12288   # two 6144 intervals: a lone prefill spans them in one step ...
+    prefill-span: 2
     busy-prefill-chunk: 3072
-    checkpoint-interval: 6144   # one max-num-batched-tokens chunk: ...
+    checkpoint-interval: 6144   # one interval: ... prefix resume grid stays 6144 (118, 177)
```

Nothing else changed. Geometry log on the new config:
`chunk geometry: ... checkpoint interval 6144, max_tok 12288 -> prefill chunks of at most 12288` /
`a prefill alone in its step spans up to 2 intervals from its second interval on; every other step
is planned at 6144 tokens`.

- `docs/GUIDE.md` `max-num-batched-tokens` default `8192` (and `checkpoint-interval` default `2048`)
  are the generic engine key table, not the Mac daily — **untouched**; the `docs/GUIDE.md`
  "Prefill Chunking" paragraph (`2048`–`4096` typical) is generic guidance — untouched.
- Other shipped configs/docs naming `6144` (`docs/ARCHITECTURES.md` chunk-shape note,
  `docs/RADIANCE.md` Qwen/other-model recipes, `docs/TP3.md` dims, `configs/`) are other models /
  chunk shapes — untouched.
- Engine fallback `core/rad_core.h:1120` `max_tok = 2048` is not the daily path (the yaml sets it) —
  left untouched. `--prefill-span` default 1 stays in the engine; the daily opts in.

## 2. Bar: base vs new (`:8020`, unprofiled, fresh prompts, greedy 4, 3 reps/depth)

Same build (`scripts/mac/mac-build.sh` from this worktree; only the yaml differs), daily `:8000`
stopped, `:8010` untouched, one engine at a time. Prompts: fresh nonce in `~/m178/prompts`, one
distinct ~8k / ~32k / ~64k prompt per rep (same generator as 177), `cache_n 0` on every request.
A 1 054-token warm-up precedes the reps in each serve.

| config (`max_tok` / `interval` / span) | depth | reps prompt_n | prompt_ms (3 reps) | mean ms | tok/s (3 reps) | mean tok/s |
|---|---|---:|---|---:|---|---:|
| base (6144 / 6144 / 1) | 8k | 8 176 / 8 037 / 8 042 | 3 213.5 / 2 979.0 / 3 010.8 | 3 067.8 | 2 544 / 2 698 / 2 671 | 2 638 |
| new (12288 / 6144 / 2) | 8k | 8 176 / 8 037 / 8 042 | 2 615.1 / 2 439.9 / 2 452.0 | 2 502.3 | 3 126 / 3 294 / 3 280 | **3 233** (+22.6 %) |
| base | 32k | 32 110 / 32 023 / 32 033 | 10 843.6 / 10 816.7 / 10 812.0 | 10 824.1 | 2 961 / 2 961 / 2 963 | 2 962 |
| new | 32k | 32 110 / 32 023 / 32 033 | 9 390.8 / 9 370.3 / 9 365.3 | 9 375.5 | 3 419 / 3 418 / 3 420 | **3 419** (+15.5 %) |
| base | 64k | 64 189 / 64 035 / 64 050 | 22 920.4 / 22 818.4 / 22 794.3 | 22 844.4 | 2 801 / 2 806 / 2 810 | 2 806 |
| new | 64k | 64 189 / 64 035 / 64 050 | 19 120.1 / 19 020.9 / 18 989.1 | 19 043.4 | 3 357 / 3 367 / 3 373 | **3 366** (+20.0 %) |

Bar: ≥ 3 000 tok/s at BOTH 32k and 64k (prompt_ms ≤ 10 703 / ≤ 21 396) — **PASS**
(3 419 / 3 366; every rep ≥ 3 357). 8k improved (+22.6 %). These reproduce 177's single-rep
ceilings (base 2 964 / 2 802 → new 3 424 / 3 364).

## 3. Exactness

**Spec-OFF** (`num-speculative-tokens: 0`, `draft-hybrid: off`, `draft-depth: fixed`), greedy,
`max_tokens 16`, same fresh serve per arm (`~/m178/exact`), prompt salted identically in both arms:

| prompt | base md5 / len | new md5 / len | identical |
|---|---|---|---|
| doc (2 346 tok) | `60676ab8` / 16 | `60676ab8` / 16 | **yes** |
| ~8k (8 187 tok incl. salt) | `9953b2dc` / 16 | `9953b2dc` / 16 | **yes** |

The 8k spec-OFF prefill also ran 3 041 → 2 417 ms (−20.5 %), consistent with the bar table.

**Spec-ON** (daily config) greedy-4 content md5s drift on near-ties, as 177 saw:
- 8k: base `8d0166e1` / `618c9be3` / `cc6c3a48` vs new `793fd8ad` / `757acf6a` / `cc6c3a48`
  (rep3 identical; reps 1–2 differ — both prompts are continuation-style and near-tie sensitive).
- 32k: base `b4892c85` / `757acf6a` / `757acf6a` vs new `b4892c85` / `907bb764` / `757acf6a`
  (rep1/rep3 identical; even base's own rep2 differs from rep3).
- 64k: base `78e17829` / `61b29cd3` / `152093ce` vs new `78e17829` / `61b29cd3` / `2b15532b`
  (rep1/rep2 identical; rep3 differs).
All four-token strings are coherent; the spec-OFF table is the exactness assertion.

## 4. Decode path unchanged (probe, 175b method)

Doc prompt 2 346 tokens, greedy `max_tokens 120`, spec ON, 3 reps per arm (`~/m178/decode`):

| arm | step_ms (r1/r2/r3) | tok/step | md5 (3/3) |
|---|---|---|---|
| base | 43.6 / 44.4 / 44.4 | 2.73 / 2.67 / 2.79 | `53010bc8` |
| new | 43.6 / 44.3 / 44.3 | 2.73 / 2.67 / 2.79 | `53010bc8` |

Identical md5 and tok/step every rep; step within noise (≤ 0.1 ms). Config-only, no decode code
touched.

## 5. Memory, smoke

- Arena: base 3.77 GiB → new 6.93 GiB (the 12288-token span, same as 177's span-2 row); card
  settled 334.00 → 330.44 GiB free out of 512 GiB, no OOM, no arena spill, no allocator warnings
  in either log (only the expected `--debug-accept-reference-kernels` note). 64k ×3 + 32k ×3 +
  8k ×3 all completed; log tail clean.
- Smoke (same new-config serve, after the perf reps): 4 doc prompts coherent and finished
  (`stop`/`length`), image prompt → `Red`. No crash, `:8020` stopped cleanly afterwards.

## 6. Gate, state

- Gate: **PASS `f5989b1a5e65b009` on `d4bed2ba`** (first attempt FAIL `b050e7403e943a65` was
  the known ccache `__FILE__` trap only: `text_test`/`quant_test`/`recipe_test` objects rebuilt
  `CCACHE_DISABLE=1`, then `trigger_test` object on the next pass; build-host 203/203, build-mac
  5.2 s, smoke-mac ok).
- Artifacts: `~/m178/` on the Mac and host copy (cfgs, `logs/perf_{base,new}.log|.jsonl`,
  `decode/`, `exact/`, `prompts/`, scripts `run178_perf.py`, `arm178.sh`, `run170.py`, specs).
- Mac state: `:8020` stopped, daily `:8000` **left down** (parent restores), `:8010` never touched.
  Fork `night/178-prefill-chunk` pushed (verified `ls-remote` == `HEAD`); no merge.
