# 87 — Prefill first-touch + Mac daily config bake (+ TF same-prompt battery)

Size M–L · Base `mac/metal` @ `7524d867` · Branch `night/87-prefill-firsttouch-daily-bake`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/87-prefill-firsttouch-daily-bake` to `fork`, fill Result + MEMORY.md.

## Where we are (slice 86 Result, quiet Mac `:8020`)

- `mac/metal` @ `7524d867`, gate `971f5a6bf8a70c42` PASS. Mac serve config `mac86.yaml` (= `mac85.yaml` = `mac84.yaml`).
- Spec ON quiet: 29×37 **205.9** tok/s, 17×23 **59.39**, Hello **21.46**, haiku **12.63**.
  Spec OFF: 29×37 24.37, 17×23 21.60, Hello 21.67, haiku **16.92**. Four answers byte-identical.
- Haiku acceptance diagnosed: DSpark head proposal quality (slot-0 4/16, confidently wrong), not a Mac loss.
  Default spec config (`num-speculative-tokens 5`, `spec-ngram 0`, `draft-hybrid on`) dominates; no change.
- Verify 14-row block ~75 ms; host-fallback op types 24; `gemm_nt_f32` 0.28–0.48/46, `mhc_post_collapse_rmsnorm`
  0.46–0.61/78, `rope_rows_roundtrip` fused.
- **Open since slice 80/84/85: first-prefill first-touch cost.** `token_map` ≈ 2.07 s on the FIRST prefill only
  (next call +0.093 ms) and `embed_lookup_ggml` ≈ 0.60 s — unexplained; suspected first-touch / page-in of
  large buffers. This is the last known multi-second stall before the Mac daily is presentable.
- AMD daily `:8010` is **up now** (200 on `/v1/models`); it was refused for the whole 86 child session.

## Scope

### A. Prefill first-touch (investigate, fix if safe, else document)

1. Fresh serve on `:8020` with `mac86.yaml`; capture the first request's per-phase timings from the serve log
   and the profile. Locate `token_map` (2.07 s) and `embed_lookup_ggml` (0.60 s) in the code: is the cost host
   (loop / table build / allocation / zeroing) or GPU (first dispatch, PSO creation, buffer touch)? Measure
   with a host timer around the call and a second call to confirm it is once-only. Also total time to first
   token after model load (cold start) and the second request's time.
2. Fix only if the fix is small and exact: e.g. compute the table on GPU, or defer/stream it, or pre-touch it
   at load time so the *first request* is not the one paying it (a load-time pre-touch is fine if load gets
   slower by the same seconds — the daily restarts rarely). No new big host buffers. Four answers must stay
   byte-identical; if nothing safe, write the diagnosis in Result so we can decide.
3. Prefill throughput (real text, not filler shuffles): prompt sizes ~512, ~2k, ~8k tokens (cut from a real
   text already on the Mac — e.g. a large README/source file or the GOAL/MEMORY docs; never download), one
   `max_tokens: 1..4` request each, report **prompt tokens/s** per size and whether cached prefix is reused.
4. Long-context sanity on the Mac build: one ~4k-token prompt generating 4096 tokens to completion without
   hang/error (the Mac analog of long4096; at ~200 tok/s that is ~20 s — no need for 4 concurrent streams).
   Second turn with the same prefix: prefix cache hit reported, faster prefill.
5. `embed_lookup_ggml` 0.60 s: same treatment as `token_map`.

### B. Mac daily config bake (config + launcher draft only; nothing installed)

6. Read the AMD daily `daily-host.yaml`
   (`/home/don/llms/research/radiance/ds41-daily/ds41-1214-marker-literal-20261218/daily-host.yaml`) and list
   every field with the Mac value (context length, KV, `num-speculative-tokens: 5`, `spec-ngram: 0`,
   `draft-hybrid: on`, `draft-expert-placement: host` → Mac value, sampling defaults, etc.).
   Write the Mac daily config into the repo (`deploy/mac/mac-daily.yaml` or wherever the repo keeps serve
   configs — follow existing layout) with comments only where the Mac value differs and why, plus a one-command
   launcher draft (`scripts/mac/serve-mac-daily.sh`: builds nothing, runs the installed binary with this
   config, port `:8000` as a parameter default `8000` so `:8020` can be used for tests). **Do not install a
   LaunchAgent and do not stop TensorFold** — the cutover is a later parent step.
7. Serve the baked config on `:8020` and run the acceptance: quiet spec ON and OFF benches (29×37, 17×23,
   Hello, haiku) — same numbers as 86 expected; four answers byte-identical.
8. Quality-by-identity cross-check: send the four bench prompts to the AMD daily `:8010` (read-only, greedy,
   small max_tokens) and compare text with the Mac build's answers. Same text = same quality. If `:8010` is
   down again, note and skip.

### C. TensorFold same-prompt battery (read-only, TF stays live on `:8000`)

9. Query TensorFold `:8000` (OpenAI-compatible; auth key in `/home/don/.hermes/.env` — grep `TF_` there;
   do not print secrets) with the same four bench prompts plus two more (one short code prompt e.g. "write a
   python function to reverse a string", one ~1–2k-token document-summary prompt) at greedy, same
   max_tokens as the Mac bench. Record TF's tok/s per prompt (from usage fields if present, else wall clock
   minus TTFT with streaming) and its answers. Build the per-prompt Mac-vs-TF table in Result — this is the
   parity table for the cutover. Keep requests small (these hit the live service).

### D. Bench + proof

10. kbench vs libref for any touched row (if code changed); gate PASS; commit + push; Result + MEMORY.md.
    `:8020` stopped at the end; TensorFold `:8000` and AMD `:8010` untouched.

## Discipline

- Build `scripts/mac/mac-build.sh`; SSH `-i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`;
  single rsync target `~/ai/src/radiance-mac`. `:8020` only for test serves, `cache_n` 0, stop when done.
- Never touch TensorFold `:8000`/LaunchAgent or restart AMD `:8010`.
- Exactness: scalar summation order = libref; kbench fixture + the four serve answers byte-identical
  (`1073`; exact winter haiku `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`;
  `17 multiplied by 23 is **391`; `Hello! How can\n can I help`).
- Quiet bench: TensorFold idle before/after each accepted rep; discard TF-contended runs (86's sweep risk).
- `/home` 69 G free: if the host build hits ENOSPC delete `build-host` in OLD merged worktrees
  (`.worktrees/night/70..85-*/build-host`, recomputable), never model files.
- Harbor gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json --repo <worktree>`;
  evidence under `~/llms/research/harbor/.harbor/evidence/`.
- Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0`. Note: earlier today
  Codeberg rejected ref-updates with `cannot lock references` for a while (another agent pushing the same
  repo); retry a few times before giving up.
- Pre-existing caveats unchanged: rec74 libref host `mhc_mix` hc=8 mismatch, 22 unrelated Metal `device_test`
  fails, `attn_sparse_sink` `precise::exp` rel 5.34e-05, stale iq2/iq3 `rows_*` fixtures, M=1-only MXFP4
  fixture, `--profile-ops` negative GPUEndTime tail rows / `embed_lookup_planes` host sync-attribution artifact.

## Result (2026-12-20; child deleg_f08a704d died HTTP 402 after gate PASS — finished from recovered artifacts)

Gate **`9810e233ff4508c3` PASS** (build-host, build-mac, smoke-mac). kbench: all 1272/1272 (worst rel_l2 4.20e-04),
f32 80/80, fused 3/3. WIP commit **`0f49f1c3`**; branch **not merged**. Mac serve ran from `~/rad87-repo` (worktree copy)
via `scripts/mac/serve-mac-daily.sh 8020`.

### A. First-touch (fixed, partly) and prefill throughput

- First prefill cost was host page-in of Metal shared buffers. 86 profile: first table **3466 ms**
  (token_map 2252, embed_lookup_ggml 662, embed_lookup_planes 204, gemm_nt_ggml 119).
- Fix: `rad_dev_prefault_all()` at engine start first-touches every ≥16 MiB shared buffer once
  ("metal prefault: 6 buffer(s) >= 16 MiB first-touched in 330–381 ms"; load ~18.7–19.1 s).
- After: first table **2317.8 ms** (1231 rows; attn_sparse_sink 767, gemm_nt_ggml 453, embed_lookup_ggml 240,
  embed_lookup_planes 193) = **−33%**; token_map gone from top (73–132 ms/call); embed_lookup_ggml 662 → 240.
  Cold 29×37 `prompt_ms` **2624.4 ms**. Still ~2.3 s on the first request (ops on <16 MiB buffers, mainly
  `attn_sparse_sink` 767 ms) → open.
- Prefill tok/s (post-fix, baked Mac daily config, `max_tokens` 2): 819 → **50.83** · 2989 → **54.18** ·
  9726 → **37.97**; long4k prompt 5414 → 53.19 · 2394 → 42.78 · 2391 → 64.12. `cache_n` always 0.

### A4. Long context — new finding: decode collapses with context

| ctx/prompt | generation | result |
|---|---|---|
| 19 (29×37) | 3 tok | 14.6 ms → **205 tok/s** (equals 86 quiet) |
| ~20 (code) | 128 tok | 5213 ms → 24.6 tok/s |
| 12 (haiku) | 23 tok | 2551 ms → 9.0 tok/s (DSpark, known) |
| 2337 (doc) | 128 tok | **66,934 ms → 1.91 tok/s** |
| 5414 → 9500 (long4k) | 4096 tok | **4,807,000 ms → 0.85 tok/s**, finish length, no error |

Per-token decode time grows with context (≈5 ms at ctx 22 → ≈40 ms at ~85 → ≈520 ms at 2.3k → ≈1.17 s at
5.4–9.5k). The earlier probe's 4096-token request timed out at 1500 s; long4k did it in 80 min.
- **Prefix cache miss**: turn2 with same prefix (2391 tok) `cache_n 0`, prompt 37.3 s again.
- **11k prompt kills the engine**: prefill_p12k prompt 11,019 → after 126.6 s step 0 failed:
  `moe_gemm_ggml … the weight stager could not stage this op's weights` (file tier 4208 demand reads, 19.24 GiB;
  hint: raise --host-pool-mib) → HTTP 500 then 503; engine stopped. Baked `host-pool-mib: 4096` too small for ~11k.
  → slice 88 items: context-scaling decode (attention path), prefix checkpoint hit, host-pool sizing.

### B. Mac daily config bake + acceptance

- `deploy/mac/mac-daily.yaml` (field-by-field AMD comparison in its comments; spec ON 5 / ngram 0 / hybrid on)
  + `scripts/mac/serve-mac-daily.sh [PORT]` (default 8000; no install, no LaunchAgent). Nothing installed.
- Benches on :8020 **not quiet**: TF ran 1–2 requests throughout (clean=False all reps). Contended:
  ON 29×37 **115.4–131.9** · haiku 6.8–8.5 · 17×23 32.3–40.1 · hello 11.9–13.5;
  OFF 29×37 13.8–16.2 · haiku 10.2–11.1 · 17×23 13.5–14.0 · hello 11.5–13.3. 4 reps each, 1 sha/tag;
  the quiet probe rep of 29×37 (14.6 ms/3 tok) = 205 tok/s matches 86. Four answers byte-identical
  (`be1722b1d104ffb2`, `4844c23e1041c41d`, `7da5942d2d08f248`, `4a134b7d15d09de3`).
- AMD `:8010` cross-check: 29×37, haiku, 17×23 shas identical; hello text identical but AMD stopped at 6
  tokens (max_tokens) vs Mac 8 → same text.

### C. TensorFold same-prompt battery (greedy, :8000 read-only, streaming ttft)

| prompt | prompt_n | TTFT s | prefill tok/s | comp | wall s | decode tok/s |
|---|---|---|---|---|---|---|
| 29×37 | 19 | 0.147 | 129 | 3 | 0.19 | 46.5 |
| haiku | 12 | 0.123 | 97.6 | 21 | 0.46 | 59.3 |
| 17×23 | 13 | 0.118 | 110 | 8 | 0.18 | 112.9 |
| hello | 5 | 0.101 | 49.5 | 8 | 0.23 | 54.3 |
| code | 13 | 0.118 | 110 | 128 | 1.31 | 106.5 |
| doc | 2337 | 2.383 | **981** | 128 | 3.94 | **81.6** |

TF text differs on haiku and long answers (different engine/sampling path; same prompt text). Mac-vs-TF: Mac wins
ctx≈20 (205 vs 46.5) but TF is ~22× on 2.3k prefill (981 vs 45) and ~43× on decode at 2.3k (81.6 vs 1.9).

### Verdict

87 done as far as the gate: prefault fix is exact (kbench, 4 answers), config baked, TF parity table exists.
**Cutover not yet**: daily chat >1k context on Mac would crawl (0.85–1.9 tok/s) and an 11k prompt stops the
engine on host-pool-mib 4096. Slice 88 = prefill + context-scaling decode + prefix cache + pool sizing.
`:8020` stopped; TF `:8000` and AMD `:8010` untouched. `~/ai/models/DeepSeek-V4.1-Flash-1214` rsync (AMD→Mac stock
weights) ran concurrently starting ~20:01 (separate path, not a bench input).
