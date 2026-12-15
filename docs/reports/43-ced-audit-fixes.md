# 43 — CED audit: fix rank guard, cut-layer waste, compressor bound

**Branch:** `night/43-ced-audit-fixes` (base `night/42-1214-ngram-verify`)
**Status:** in progress

## Kickoff brief

Task: apply the three safe, localized fixes from the read-only CED audit of
`3e7add5b:arch/deepseek41/deepseek41.cpp`:

1. Gate the `step()` CED dispatch on `m.aw == m.g.world` so TP3's attention-zero rank
   takes the same full schedule as the attention ranks instead of entering `step_ced`
   alone and diverging on collective payloads/order.
2. In `step_ced`'s cut-layer `kvonly` pass, skip the attention/output work (`L.attn`,
   `L.o_f`/`o_rope`/`o_q`, the `o_a` GEMMs) and skip `q_b`/`q_rope`; keep `q_a`/`q_an`,
   compressor, indexer, `kv_g` and `kv_st` intact.
3. In `step_ced`'s `ctail` setup copy the stock compressed-row bound
   `rows = min(m.work, ceil(T / r) + S)` and issue `k_gemm` at `ctail ? m.work : rows`
   exactly as stock `step()` does.

Plan:

1. Commit this kickoff brief.
2. Confirm field names (`m.aw`, `m.g.world`) and apply the three edits to
   `arch/deepseek41/deepseek41.cpp`, one logical commit each.
3. Run the `radiance-1214-hip` gate (configure + build, no card opened) against this
   worktree and record the evidence digest and `build/bin/radiance`.
4. Finish the report: before/after snippets for the three edits, remaining audit
   findings (replay/pinned-buffer, TP3 now gated, DSpark stale taps, 4096-row inertness,
   `wskip` validation, missing CED tests), no live freeze/CURRENT change, and `:8010`
   healthy on `ds41-1214-uncensored-dspark-20261215` with watchdog active.
5. Append one durable line to `MEMORY.md` with the gate result and push the branch.

Acceptance: `radiance-1214-hip` configure + build pass with `build/bin/radiance`
present; report lists the three edits with before/after snippets and the remaining
audit findings; no live freeze/`CURRENT` change; `:8010` remains healthy on
`ds41-1214-uncensored-dspark-20261215` with `serve-watchdog.timer` active.
