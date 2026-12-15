# 43 — CED audit: fix rank guard, cut-layer waste, compressor bound

**Branch:** `night/43-ced-audit-fixes` (base `night/42-1214-ngram-verify`)
**Status:** complete — `radiance-1214-hip` gate passed (digest `1542700523bdf8f7`).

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

## Changes

### 1. Rank-identical CED dispatch (`step()`)

`m.aw` is the attention world (`geometry()`, `arch/deepseek41/deepseek41.cpp:433,932-941`)
and `m.g.world` is the process world; at TP3 `aw < world` (two attention ranks plus one
attention-zero rank), so the attention-zero rank previously entered `step_ced` while the
others took the full `step()`.

Before:

```cpp
    /* The CED prefill keeps the 2.7 encoder/decoder split; decode stays on the 2.9 step. */
    if (m.ced && m.ced_cut > 0 && batch->n_tok > 1024 && batch->n_out <= 1) {
        step_ced(x, batch);
        return;
    }
```

After:

```cpp
    /* The CED prefill keeps the 2.7 encoder/decoder split; decode stays on the 2.9 step. */
    /* The split assumes the attention world covers every rank (m.aw == m.g.world): at TP3 the
     * attention-zero rank would otherwise take step_ced alone while the attention ranks take the
     * full step, diverging on collective payloads/order. */
    if (m.ced && m.ced_cut > 0 && m.aw == m.g.world && batch->n_tok > 1024 &&
        batch->n_out <= 1) {
```

### 2. Cut-layer `kvonly` skips attention/output work (`step_ced`)

The cut layer's `kvonly` duty in the encoder pass now skips the query continuation
(`q_b`, `q_rope`) and the whole attention/output block (`L.attn`, `L.o_f`/`L.o_rope`/`L.o_q`,
and every `o_a` GEMM over all `T` rows). `q_a`/`q_an` stay because the indexer query reads
`qrn`; compressor, indexer, `kv_g` and `kv_st` are unchanged.

Before:

```cpp
                const auto q_b = [&] { lin_issue(x, m, L.q_b, T, brows(m.qrn, T), L.wq_b, brows(m.q, T)); };
                const auto q_rope = [&] { RAD_ISSUE_N(x, L.q_rope, T, brows(m.q, T), brows(cs, g.max_ctx), pos); };
...
                if (r > 0) {
                    ... L.attn ...
                } else {
                    ... L.attn ...
                }
                if (L.o_f) {
                    ... L.o_f ...
                } else {
                    ... L.o_rope / L.o_q ...
                }
                const int64_t gd = HD / m.gr;
                for (int j = 0; j < m.gr; ++j)
                    lin_issue(x, m, L.o_a[(size_t)j], ...);
```

After:

```cpp
                const auto q_b = [&] {
                    if (!kvonly) lin_issue(x, m, L.q_b, T, brows(m.qrn, T), L.wq_b, brows(m.q, T));
                };
                const auto q_rope = [&] {
                    if (!kvonly)
                        RAD_ISSUE_N(x, L.q_rope, T, brows(m.q, T), brows(cs, g.max_ctx), pos);
                };
...
                if (!kvonly) {
                if (r > 0) {
                    ... L.attn ...
                } else {
                    ... L.attn ...
                }
                if (L.o_f) {
                    ... L.o_f ...
                } else {
                    ... L.o_rope / L.o_q ...
                }
                const int64_t gd = HD / m.gr;
                for (int j = 0; j < m.gr; ++j)
                    lin_issue(x, m, L.o_a[(size_t)j], ...);
                }   /* !kvonly */
```

### 3. Compressor `ctail` row bound and `k_gemm` (`step_ced`)

Copied from stock `step()`: the compressed rows are bounded by `min(m.work, ceil(T/r)+S)`
instead of always `m.work` (2× excess work at ratio 2; for ratio > 2 `rows*r` exceeded the
`2*W` stage), and `k_gemm` still issues at `m.work` when `ctail`.

Before:

```cpp
                        rows = m.work;
...
                const auto k_gemm = [&] {
                    if (srcw) lin_issue(x, m, L.k_gemm, rows, brows(m.lat, rows), L.ik_w, brows(m.ik, rows));
                };
```

After:

```cpp
                        rows = std::min<int64_t>(m.work, (T + r - 1) / r + S);   /* the most work items */
...
                const auto k_gemm = [&] {
                    /* At m.work: the GEMM's split rule follows its rows. Rows past the work-item bound hold no
                     * work item, and nothing bounded reads their keys. */
                    const int64_t kr = ctail ? m.work : rows;
                    if (srcw) lin_issue(x, m, L.k_gemm, kr, brows(m.lat, kr), L.ik_w, brows(m.ik, kr));
                };
```

## Gate

Command:

```text
bun /home/don/llms/research/harbor/workflow/src/verify.ts --recipe radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/43-ced-audit-fixes --json
```

Result: `verdict: pass`, `status: passed`, digest `1542700523bdf8f7`.

```json
{
  "recipe": "radiance-1214-hip",
  "steps": [
    {"id": "configure", "exit": 0, "status": "passed"},
    {"id": "build", "exit": 0, "status": "passed"}
  ],
  "digest": "1542700523bdf8f7"
}
```

Evidence: `/home/don/llms/research/harbor/.harbor/evidence/2026-12-15T21-14-13-003Z-radiance-1214-hip-1542700523bdf8f7.json`.
`build/bin/radiance` is present (24,756,120 bytes, built at 15:14 from HEAD `cf5620e6`).
The HIP recipe is configure + build only; no card was opened.

## Remaining audit findings (follow-ups)

- **Replay / pinned-buffer:** the CED band reuses one pinned host block in `ced_bounds`
  (`arch/deepseek41/deepseek41.cpp:2649-2671`) and has no runtime replay or pinned-buffer
  test; left as follow-up.
- **TP3 now gated:** fixed by change 1 — `m.aw == m.g.world` keeps all TP3 ranks on the
  same `step()` path.
- **DSpark stale taps:** `step_ced` writes `L.tap` into `m.dsp.src` only for rows the
  running layer covers; layers above `ced_cut` only write the band rows `[R0, R0+tail)`,
  leaving rows outside the band stale. Follow-up.
- **4096-row inertness:** the split's dispatch requires `batch->n_tok > 1024`; with
  1024-token prefill chunks a 4096-token prompt never enters `step_ced` unless the chunk
  size is raised above 1024. Follow-up.
- **`wskip` validation:** `wskip = ((int64_t)wb->seqused_h[0] - T) / bs_w` at
  `arch/deepseek41/deepseek41.cpp:2816` is used to rebase the window block table without
  a non-negative / `< block_table_pitch` check. Follow-up.
- **Missing CED tests:** `tests/` contains no reference to `ced_replay`, `ced_cut` or
  `step_ced`; follow-up.

## Live state

No live freeze or `CURRENT` change was made. The daily remains on
`ds41-1214-uncensored-dspark-20261215`:

```text
CURRENT -> /home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-dspark-20261215
health   -> {"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
watchdog -> active
```

## Artifacts

- Gate JSON: `/home/don/.hermes/profiles/harbor-abl/cache/scratch/gate-43.json`
- Harbor evidence: `/home/don/llms/research/harbor/.harbor/evidence/2026-12-15T21-14-13-003Z-radiance-1214-hip-1542700523bdf8f7.json`
