# 86 — Haiku draft-head acceptance + leftovers (rope, mhc rmsnorm, gemm_nt_f32 small-N)

Size M · Base `mac/metal` @ `81150a1c` · Branch `night/86-metal-acceptance-leftovers`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/86-metal-acceptance-leftovers` to `fork`, fill Result + MEMORY.md.

## Where we are (slice 85 Result, quiet Mac `:8020`, `mac85.yaml` = `mac84.yaml`)

- `mac/metal` @ `81150a1c`, gate `e823193e4fdd4ce5` PASS.
- Spec ON quiet: `29x37` **203.20–205.13** tok/s (14.6 ms/step, 3.0 tok/step, accepted **1/5**),
  `17x23` **56.95–57.12** (4.0 tok/step, 6/10), `Hello` **20.51–20.54** (2.0, 6/20),
  **winter haiku 12.09** (118.9 ms/step, 1.438 tok/step, accepted **6/80**) — the one prompt where
  spec ON is *slower* than spec OFF.
- Spec OFF quiet: 29×37 22.80–22.84, 17×23 20.22, haiku **15.80–15.81**, Hello 20.22–20.30.
- Four answers byte-identical both configs (`1073`; exact haiku; `**391`; `Hello! How can\n can I help`).
- Verify 14-row block **75.92–76.48 ms**: `gemm_nt_ggml` 26.72/550, `moe_gemm_ggml` 19.69/80,
  `attn_sparse_sink` 9.38/43, `logits_gemm_ggml` 5.14/2, `mhc_mix` 4.06/86, `gemm_nt` 2.16–2.22/61,
  `moe_gemm_q` 1.97/6, `gemm_nt_f32` **1.66–1.68/46** (regressed from 1.04 — slice 85's 4-col
  threadgroups on small-N M=1), `rope_rows_roundtrip` **1.51/40** (was 1.22), `row_topk` 1.28/1,
  `cast` 1.05–1.23/12, `mhc_post_collapse_rmsnorm` **0.99–1.05/38**, `stream_gate_add` 0.30/2.
  Proposal block 8.04–8.39 ms. Host-fallback op types 24.
- Acceptance context (slice 84 note): with `spec-ngram: 0` the hybrid only proposes via prompt lookup
  when it matches ≥8 tokens back; the haiku has no such span, so all its proposals are the DSpark
  head's. `daily-host.yaml` (AMD, same `.rad` family) has: `num-speculative-tokens: 5`,
  `spec-ngram: 0`, `draft-hybrid: on`, `draft-expert-placement: host`; its comment says
  "spec-ngram 12 forced draft_head_off; 0 loads the container's native 5-token DSpark block head and
  draft-hybrid lets prompt lookup fill in on long matches".
- Working memory: **"drafter never trained"** — the DSpark head ships with the `.rad` untrained, so low
  acceptance on prose is plausible; the job is to prove or disprove that it is a Mac-side loss.

## Scope

### A. Draft-head acceptance (diagnosis first; config experiments allowed; no code change unless safe)

1. **Per-position acceptance counters** for the four prompts: for proposal slots 0..4, how many were
   accepted at each slot (and what the per-step acceptance is). Does slot 0 get accepted and 1..4 die,
   or nothing at all? Print the DSpark head's top-1 proposal vs the trunk's actual token for the rejected
   ones (first few steps) so we can see whether it is near-miss or garbage.
2. **AMD same-prompt compare (read-only, ONE small request).** Send the winter haiku prompt — the
   exact prompt from the Mac bench (`~/ai/models/radiance-ds41/quiet_bench85.py`; it produced
   `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`) —
   to the AMD daily `:8010` (OpenAI-compatible `/v1/chat/completions`, greedy, max_tokens ~90) and
   record its tok/s + any usage/completion detail fields. If `:8010` is down, note it and move on —
   never restart anything on the AMD box.
3. **Spec-knob sweep, text must stay byte-identical** (verify is exact so the greedy text cannot
   legitimately change — prove it stays identical): try `spec-ngram` ∈ {0, 4, 6, 8} and `draft-hybrid`
   on/off and `num-speculative-tokens` 3 vs 5 on the haiku (+ Hello, 17×23, 29×37) and report
   acceptance / tok/s per config. Read how `spec-ngram` and `draft-hybrid` gate the DSpark head first
   (`daily-host.yaml` comment says spec-ngram 12 forced draft_head_off). Do NOT bake a Mac daily config
   — slice 87 does that; just report which setting is best per prompt and whether one config dominates.
4. Short conclusion note: is haiku 12.09 tok/s a Mac loss or the untrained head's nature? If there is
   a safe, strict win (e.g. hybrid declines faster), land it.

### B. Leftover rows (exact-order)

5. `gemm_nt_f32` small-N M=1 regression: **1.04 → 1.66–1.68/46** (slice 85's row-tiled dense kernel
   uses 4-column threadgroups even at small N → too few threadgroups). Pick the MT tile / threadgroup
   width by N so small-N M=1 is back to ≤1.04 ms while keeping the slice-85 large-N win.
6. `rope_rows_roundtrip` **1.51/40** (was 1.22 — check why it rose; Metal row if not already, else
   revert/restore the slice-83-era row).
7. `mhc_post_collapse_rmsnorm` **~1.0/38**: Metal row if it is still host.
8. `cast` 1.05–1.23/12: only if an obvious exact win.
9. Whatever else the refreshed profile shows as cheap and exact (do not re-open `gemm_nt_ggml` 26.7/550,
   `moe_gemm_ggml` 19.7/80, `attn_sparse_sink` 9.38/43, `mhc_mix` 4.06/86 — those are for later).

### C. Bench + proof (same discipline as 85)

10. Quiet spec ON (29×37, 17×23, Hello, haiku) and spec OFF — 3 reps, TensorFold idle before/after
    each accepted rep; four answers byte-identical both configs; refresh `--profile-ops`;
    kbench vs libref for touched rows; gate PASS; commit + push; Result + MEMORY.md.
    Do not chase prefill first-touch (`token_map` 2.07 s) or the Mac daily config — slice 87.

## Discipline

- Build `scripts/mac/mac-build.sh`; SSH `-i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`;
  single rsync target `~/ai/src/radiance-mac`; `:8020` only, `cache_n` 0, stop when done; never touch
  TensorFold `:8000`/LaunchAgent or restart AMD `:8010`.
- Exactness: scalar summation order = libref; kbench fixture + the four serve answers byte-identical
  (slice-82 `uint4` lesson: kbench passed, haiku changed → reverted).
- `/home` ~93% full: if the host build hits ENOSPC, delete `build-host` in OLD merged worktrees
  (`.worktrees/night/70..84-*/build-host`, recomputable), never model files.
- Harbor gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json --repo <worktree>`;
  evidence under `~/llms/research/harbor/.harbor/evidence/`.
- Pre-existing caveats unchanged: rec74 libref host `mhc_mix` hc=8 mismatch, 22 unrelated Metal
  `device_test` fails, `attn_sparse_sink` `precise::exp` rel 5.34e-05, stale iq2/iq3 `rows_*` fixtures,
  M=1-only MXFP4 fixture, rec85.rkb 8 libref-ignores-mask `stream_gate_add` fails, `--profile-ops`
  negative GPUEndTime tail rows and the host `embed_lookup_planes` 49.4/2 sync-attribution artifact.
