# 88 — Long-context decode collapse + 12k prefill + prefix cache

Size L · Base `mac/metal` @ `9026bb35` · Branch `night/88-prefill-long-context`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/88-prefill-long-context` to `fork`, fill Result + MEMORY.md.

## Where we are (slice 87 Result, 2026-12-20, gate 9810e233ff4508c3)

- `mac/metal` @ `9026bb35` (87 merged). Mac daily config baked: `deploy/mac/mac-daily.yaml`
  (spec ON 5 / ngram 0 / draft-hybrid on / host-pool-mib 4096) + `scripts/mac/serve-mac-daily.sh [PORT]`.
- 87's prefault fix works: cold first prefill 3466 → 2317.8 ms; short-ctx decode quiet **205 tok/s**.
- Prefill (max_tokens 2): 819 → 50.8 · 2989 → 54.2 · 9726 → 38.0 tok/s.
- **THE BLOCKER — decode slows linearly with context.** ~5 ms/token at ctx 22 (~205 tok/s) but
  ≈ 0.22 ms MORE per context token: ctx ~85 → ~40 ms/tok (code 128 tok, 24.6 tok/s), ctx 2337 → 523 ms/tok
  (doc 128 tok, 66.9 s = 1.91 tok/s), ctx 5.4–9.5k → ~1.17 s/tok (long4k 4096 tok = 4,807 s = 0.85 tok/s).
  0.22 ms per context token is the size of ONE Metal command-buffer round-trip → suspect a per-key/per-token
  GPU dispatch or host read-back inside the attention path (e.g. a per-position loop in `attn_sparse_sink` or the
  indexer/kv path), not bandwidth. Verify before fixing.
- **Prefix cache:** turn 2 with the identical 2391-token prefix got `cache_n 0` and re-prefilled 37.3 s.
- **11k prompt kills the engine:** prefill_p12k prompt 11,019 → after 126.6 s step 0 failed:
  `moe_gemm_ggml … the weight stager could not stage this op's weights` (file tier 4208 demand reads, 19.24 GiB;
  hint: raise --host-pool-mib) → HTTP 500 then 503; engine stopped. `host-pool-mib: 4096` too small.
- TensorFold (live `:8000`, greedy): 29×37 46.5 tok/s · code 106.5 · doc 2337 prefill **981** tok/s, decode **81.6**.
- Open caveats: rec74 libref host `mhc_mix` hc=8 mismatch; 22 unrelated Metal `device_test` fails;
  stale iq2/iq3 fixtures; M=1-only MXFP4 fixture.

## Scope

### A. Diagnose the context-scaling decode (investigate first, measure before touching code)

1. On `:8020` with `mac-daily.yaml`: decode a fixed short prompt to 256 tokens at a pre-filled ~2.3k context
   (one prompt, same text twice) with `--profile-ops` (or the serve per-op profile) — per-op ms for one decode
   step at ctx 22 vs ctx 2.3k. Also run spec ON vs OFF (`--num-speculative-tokens 0` or config) to split
   spec-verify cost from the base step.
2. Name the op that grows with context and its scaling (per-context-token cost, number of dispatches/syncs).
   Write the finding down before changing anything.

### B. Fix the dominant path (Metal, general — any model/TP, no lab special cases)

3. Likely targets (pick by the profile): per-position sync/dispatch loop in `libr4d/r4d_ds41_attn_metal.mm` /
   `r4d_ds41_attn.metal` (`attn_sparse_sink`), a host read-back per token, or spec-verify walking positions one
   by one. The fix should make one decode step at ctx ~2.3k cost ≈ a few ms over ctx 22 (TF's 12 ms/token is
   the yardstick). Do NOT trade exactness: the four serve answers must stay byte-identical (below).
4. If the cost turns out to be the indexer/top-k or kv_store read, say so and fix there.

### C. 12k prefill survives

5. Size the host pool so an ~11–12k-token prompt completes on the baked daily config (raise `host-pool-mib`
   and/or make it follow the model's largest MoE weight set; do not just document a bigger flag in the task).
   Re-run `m87_pfx12k.py` (Mac `~/m87_pfx12k.py`, 11,019 tokens) to completion — no 500/503, engine alive.

### D. Prefix cache (investigate; fix or document)

6. Find why turn2 with the same 2391-token prefix reports `cache_n 0`: is prefix reuse implemented on this
   path at all / knob off in `mac-daily.yaml` / broken on Metal? Fix if small (config or one bug), else state
   plainly in Result what would be needed.

### E. Bench + proof

7. Same-prompt table after the fix: 29×37 (ctx 19), code (128 tok), doc 2337 (128 tok), long4k prompt
   5414 → 2048 tok. Report prompt tok/s, decode tok/s, `cache_n`, wall. Compare to TF rows above.
8. Any touched row: kbench vs libref. Gate PASS; commit + push; Result + MEMORY.md; `:8020` stopped;
   TensorFold `:8000` and AMD `:8010` untouched.

## Discipline

- Build `scripts/mac/mac-build.sh`; SSH `-i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`;
  single rsync target `~/ai/src/radiance-mac`. `:8020` only for test serves; stop when done.
- Never touch TensorFold `:8000`/LaunchAgent or restart AMD `:8010`.
- Exactness: scalar summation order = libref; kbench fixture + the four serve answers byte-identical
  (`1073`; exact winter haiku `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`;
  `17 multiplied by 23 is **391`; `Hello! How can\n can I help`).
- `/home` 91 G free: if the host build hits ENOSPC delete `build-host` in OLD merged worktrees
  (`.worktrees/night/70..86-*/build-host`, recomputable), never model files.
- Harbor gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json --repo <worktree>`;
  evidence under `~/llms/research/harbor/.harbor/evidence/`.
- Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0`. Codeberg sometimes rejects
  ref-updates with `cannot lock references` — retry a few times before giving up.
- The AMD→Mac stock-weight rsync (DeepSeek-V4.1-Flash-1214 → `~/ai/models/`) may still be running the first
  ~45 min: it is NOT a bench input; Mac CPU/disk contention is possible early on.
