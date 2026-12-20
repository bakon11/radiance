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
