# 45 — CED replay/pinned-bounds fix

**Branch:** `night/45-ced-replay-fix` (base `night/44-ced-runtime-verify`)
**Status:** complete — `radiance-1214-hip` gate passed (digest `8af2ba709fa77829`);
runtime repro fixed and verified on spare `:8011`; daily restored on `:8010`.

## Kickoff brief

Task: fix the deterministic CED replay/pinned-bounds defect reproduced by slice 44. In
`arch/deepseek41/deepseek41.cpp`, add `rad_arch_pass_key` so a prefill pass that `step()` routes
to the CED split returns 0 (issued live every time, never recorded/replayed), while normal
decode tape behavior stays keyed; and remove the shared mutable pinned `ced_cu_h` bounds block by
caching an immutable pinned `{0, rows, rows}` triplet per distinct `rows`, with the step failing
if bounds setup fails after CED is chosen. Then verify the s44 repro on spare `:8011` (same prompt
P before/after a different-tail L pass, and concurrent different-tail prefills) against the
CED-off/full reference, capture pass-counter/debug proof that CED prefill is unkeyed and not
replayed, smoke the three slice-43 fixes (6144-token parity, cold/warm prefill tok/s, no crash),
restore `:8010` on `ds41-1214-uncensored-dspark-20261215` with the watchdog active, write the
report with before/after edits and remaining audit follow-ups, and run the `radiance-1214-hip`
gate.

Plan:
1. Commit this kickoff brief.
2. Add `rad_arch_pass_key` to `arch/deepseek41/deepseek41.cpp` with rank-local model lookup and
   the exact `step()` CED dispatch predicate; keep decode/non-CED passes nonzero.
3. Replace the single mutable pinned bounds block with an immutable per-`rows` pinned cache owned
   by `Model` (freed in model teardown), and fail the step when CED bounds setup fails instead of
   silently falling back to a different schedule.
4. Run the `radiance-1214-hip` configure + build gate.
5. Boot the branch binary alone on spare `:8011` (watchdog stopped, daily down): run s44 prompt
   P/L repro and concurrent different-tail prefills with CED on and CED off; compare content and
   logprob hashes; capture `/stats` pass counters and debug logs; measure 6144-token cold/warm
   prefill tok/s and confirm no crash.
6. Restore the daily on `:8010`, verify health and `serve-watchdog.timer`, finish the report with
   before/after edits, commands, numbers, pass-counter proof and remaining audit follow-ups,
   append durable memory, push the branch, and run the gate.

Acceptance: `docs/reports/45-ced-replay-fix.md` records the edits with before/after, exact repro
commands, byte/logprob parity and speed numbers, pass-counter proof, and remaining audit
follow-ups (DSpark stale taps, 4k gate, wskip validation, CED tests); `harbor gate`
(`radiance-1214-hip` configure + build) passes; branch pushed if credentials allow; `:8010`
healthy on `ds41-1214-uncensored-dspark-20261215` with watchdog active; no code changes outside
`Files`.

## Changes

### 1. CED-eligible passes are unkeyed (`rad_arch_pass_key`)

`Ctx::pass_key` returns 0 for a pass when the architecture callback returns 0, which runs the pass
live and never records or replays it. The callback was added with the exact signature from
`abi/rad_builder.h:2494` (`uint64_t rad_arch_pass_key(RadCtx*, const RadBatch*, const int32_t*)`)
and the exported symbol the loader resolves (`core/plugin/loader.cpp:274-275`). The model is
looked up rank-locally as `models[rad_rank(c)]`, matching this plugin's single-instance
`models[MAX_RANKS]` declaration/step lookup (no `RAD_ARCH_MULTI_INSTANCE`). The callback returns 0
for exactly `step()`'s dispatch into `step_ced()` (`arch/deepseek41/deepseek41.cpp:3229` in the
base): `m.ced && m.ced_cut > 0 && m.aw == m.g.world && batch->n_tok > 1024 &&
batch->n_out <= 1`. Every other pass returns 1, leaving decode/normal tape behavior keyed by
`Ctx::pass_key`'s batch/arena key as before; `step_ced()`'s band writes `m.ced_cu`/`m.ced_used`
outside the op graph, so it must never replay.

Before (no callback in `arch/deepseek41/deepseek41.cpp`):

```cpp
RAD_ARCH_PLUGIN(deepseek41, "deepseek41", "", "0.1.0", ...)
#endif
```

After:

```cpp
static uint64_t pass_key(RadCtx* c, const RadBatch* batch, const int32_t*) {
    if (!c || !batch) return 0;
    const int rank = rad_rank(c);
    if (rank < 0 || rank >= MAX_RANKS || !models[rank]) return 0;
    const Model& m = *models[rank];
    if (m.ced && m.ced_cut > 0 && m.aw == m.g.world && batch->n_tok > 1024 &&
        batch->n_out <= 1)
        return 0;
    return 1;
}

extern "C" uint64_t rad_arch_pass_key(RadCtx* c, const RadBatch* batch,
                                      const int32_t* used_max_h) {
    return deepseek41::pass_key(c, batch, used_max_h);
}
```

### 2. Immutable per-rows pinned bounds; fail the step on setup failure

`ced_bounds()` used one shared pinned host block (`m.ced_cu_h`) overwritten every CED step; a
queued H2D copy could read a value a later step rewrote, and the recording/replay skipped the
refresh. It also returned null to `step_ced()`, which set `ced = false` per rank and could split
TP collectives. Now `Model` owns `std::map<int64_t, int32_t*> ced_bounds_h`: a `{0, rows, rows}`
triplet is allocated and written once per distinct `rows` (same-row hits are read-only), so no
block is ever rewritten while a copy is in flight; `~Model()` frees every pinned block with
`rad_dev_free(..., RAD_MEM_HOST_PINNED)` when the model is replaced or the plugin closes. If
CED was chosen and `ced_bounds()` still fails (no pinned memory / copy or buffer failure),
`step_ced()` calls `rad_step_fail()` and returns instead of falling back to the full schedule on
one rank.

Before:

```cpp
int32_t* ced_cu_h = nullptr;   /* pinned: {0, rows, used} */
bool ced_cu_tried = false;

static const int32_t* ced_bounds(RadCtx* x, Model& m, int64_t rows) {
    if (!m.ced_cu || !m.ced_used) return nullptr;
    if (!m.ced_cu_h) {
        if (m.ced_cu_tried) return nullptr;
        m.ced_cu_tried = true;
        m.ced_cu_h = (int32_t*)rad_dev_alloc(4 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);
        ...
    }
    m.ced_cu_h[0] = 0;
    m.ced_cu_h[1] = (int32_t)rows;
    m.ced_cu_h[2] = (int32_t)rows;
    ...
}

const int32_t* ced_cu = ced ? ced_bounds(x, m, ced_tail) : nullptr;
if (!ced_cu) ced = false;
```

After:

```cpp
std::map<int64_t, int32_t*> ced_bounds_h;
~Model() {
    for (auto& e : ced_bounds_h)
        if (e.second) rad_dev_free(e.second, RAD_MEM_HOST_PINNED);
}

static const int32_t* ced_bounds(RadCtx* x, Model& m, int64_t rows) {
    if (!m.ced_cu || !m.ced_used) return nullptr;
    int32_t* h = nullptr;
    const auto it = m.ced_bounds_h.find(rows);
    if (it != m.ced_bounds_h.end()) {
        h = it->second;
    } else {
        h = (int32_t*)rad_dev_alloc(4 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);
        if (!h) { ... return nullptr; }
        h[0] = 0;
        h[1] = (int32_t)rows;
        h[2] = (int32_t)rows;   /* the group's `used`: one sequence in the band */
        m.ced_bounds_h.emplace(rows, h);
    }
    ...
}

const int32_t* ced_cu = nullptr;
if (ced) {
    ced_cu = ced_bounds(x, m, ced_tail);
    if (!ced_cu) {
        rad_step_fail(x, "deepseek41: the CED band's window bounds could not be put on the card "
                         "(no pinned host memory, or the copy failed)");
        return;
    }
}
```

## Runtime verification (spare `:8011`)

Config and prompts: the s44 scratch files
(`/home/don/.hermes/profiles/harbor-abl/cache/scratch/s44/arm-race.yaml`,
`prompts.json`): TP4, container
`ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`, `max-num-batched-tokens: 6144`,
`busy-prefill-chunk: 1024`, `max-num-seqs: 4`, `no-prefix-cache: true`,
`checkpoint-interval: 0`, `num-speculative-tokens: 0`, `spec-ngram: 0`, `kv-cache-dtype: fp8`.
Only one engine ran at a time; `serve-watchdog.timer` was stopped and the daily was taken off
`:8010` with `s44/window-down.sh` before the window and restored with `s44/restore-daily.sh`.

Exact commands:

```bash
# build gate
cd /home/don/llms/research/harbor
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/45-ced-replay-fix --json

# CED-on fixed arm (boot 18 s, `ced=1 cut=20 n_layer=40 kv_max=20`)
BIN=/home/don/llms/research/radiance-r25m/.worktrees/night/45-ced-replay-fix/build/bin/radiance \
RH=/home/don/llms/research/radiance-r25m/.worktrees/night/45-ced-replay-fix/build/radiance_home \
LOG_STEPS=1 bash .../scratch/s44/boot-arm.sh 45on .../scratch/s44/arm-race.yaml 1
cd .../scratch/s45
python3 probe45.py seq A,A 1 fixon_A1.json
python3 probe45.py seq A,A,L,A 3 fixon_A_seq.json
python3 probe45.py seq P,P 64 fixon_P_pre.json
python3 probe45.py seq L 64 fixon_L64.json
python3 probe45.py seq P 64 fixon_P_afterL.json
python3 probe45.py seq H 64 fixon_H.json
python3 probe45.py seq P 64 fixon_P_afterH.json
python3 probe45.py seq F 3 fixon_F.json
python3 probe45.py conc P,L,H,A 2 64 fixon_conc.json fixon_refs64.json
bash .../scratch/s44/stop-arm.sh 45on

# CED-off reference arm (same binary, `ced=0 cut=20 n_layer=40 kv_max=20`)
BIN=... RH=... LOG_STEPS=1 bash .../scratch/s44/boot-arm.sh 45off \
  .../scratch/s44/arm-race.yaml 0
python3 probe45.py seq A,A 1 fixoff_A1.json
python3 probe45.py seq A,L,H,P 64 fixoff_ALHP64.json
python3 probe45.py seq F 3 fixoff_F.json
python3 probe45.py conc P,L,H,A 2 64 fixoff_conc.json fixoff_ALHP64.json
bash .../scratch/s44/stop-arm.sh 45off
bash .../scratch/s44/restore-daily.sh
```

`probe45.py` sends greedy `temperature: 0` chat completions with `logprobs: true,
top_logprobs: 5`, hashes content and canonical logprob JSON (the same `lp_sha` convention as the
s44 scratch files), and snapshots `/stats` before/after each request.

### Byte/logprob parity vs CED-off/full reference (clean sequential runs)

Every row matches the CED-off reference on both content sha and logprob sha:

| prompt | tokens | CED-on fixed content sha / lp_sha | CED-off content sha / lp_sha |
|---|---:|---|---|
| A, max_tokens 1 | 6144 | `d15e7843…` / `2f285c66…` | `d15e7843…` / `2f285c66…` |
| A, max_tokens 3 | 6144 | `7f9a4b41…` (`7731`) / `b146a147…` | `7f9a4b41…` (`7731`) / `b146a147…` |
| L, max_tokens 64 | 5375 | `0ffe1abd…` (`1111`) / `4c5c96c4…` | `0ffe1abd…` / `4c5c96c4…` |
| H, max_tokens 64 | 6160 | `0ffe1abd…` (`1111`) / `b3828f79…` | `0ffe1abd…` / `b3828f79…` |
| P, max_tokens 64 | 5874 | `67e53bcd…` / `d4cf50ed…` | `67e53bcd…` / `d4cf50ed…` |
| F, max_tokens 3 | 17893 | `f816a68b…` (`3374`) / `37107db3…` | `f816a68b…` / `37107db3…` |

### s44 repro fixed: same-prompt P/A before and after another tail-length pass

- **P (the s44 content repro):** P, P, L, P, H, P all returned
  `sha 67e53bcda8c7…`, `lp_sha d4cf50ed9d53…`, `"The lighthouse keeper found the map…"`
  (64 tokens). All 4 P calls are byte-identical to each other and to CED-off. Old s44 recorded
  behavior was clean P `67e53bcd…` then after L `4a14900b57…` ("Every morning, Elias…").
- **A (the s44 logprob repro):** A, A, L, A all returned `sha 7f9a4b41…`, `lp_sha b146a147…`
  (also equal to CED-off). Old s44 recorded A after G/other-tail `lp_sha 77347493…` vs reference
  `b146a147…`.
- Ordering H (`6160` tokens, two prefill chunks) did not perturb P; F (`17893` tokens, three
  chunks) also matched CED-off exactly (`37107db3…`).

### Pass-counter proof: CED prefill unkeyed, not recorded/replayed

`/stats` `passes` deltas summed over the 4 ranks:

| request | `issued_unkeyed` | `recorded` | `played` | `audited` | `issued_first` | prefill steps |
|---|---:|---:|---:|---:|---:|---:|
| CED-on A, max_tokens 1, cold | **4** | 0 | 0 | 0 | 0 | 1 |
| CED-on A, max_tokens 1, warm | **4** | 0 | 0 | 0 | 0 | 1 |
| CED-on A, max_tokens 3 (after warm) | **4** | 0 | 8 | 0 | 0 | 1 |
| CED-on P, max_tokens 64, first | **4** | 4 | 244 | 4 | 0 | 1 |
| CED-on P, max_tokens 64, repeat / after L / after H | **4** | 0 | 252 | 0 | 0 | 1 |
| CED-on F, 17893 tokens, 3 chunks | **12** | 4 | 0 | 4 | 0 | 3 |
| CED-off A, max_tokens 1 | 0 | 0 | 0 | 0 | 4 | 1 |
| CED-off A, max_tokens 3 | 0 | 12 | 0 | 4 | 0 | 1 |

Each CED-eligible prefill is exactly 4 unkeyed passes (one per TP rank), never a recorded or
played pass; decode passes stay keyed and replay (`played` increases on repeat, e.g. A
max_tokens 3, P 64). `RADIANCE_LOG_STEPS=1` logs the prefills as `step ... prefill n_seq=1
n_tok=...`, and both arm logs contain no `issued differently` / step-failure / error lines.
Bounds setup is now write-once per distinct `rows` in `Model::ced_bounds_h` (source proof in
change 2; the distinct P/L/H/F tails all ran through it and matched CED-off).

### Concurrent different-tail prefills (control on both arms)

Four simultaneous requests P/L/H/A, two rounds, `max_tokens=64` on each arm. Batched prefills
ran with `n_seq=3..4, n_tok=3072` (see arm logs), so the scheduler's batch composition varies
between rounds; CED-on and CED-off show the same class of schedule-dependent logprob/content
noise, with shared hashes across arms:

- Code prompts A/L/H: content sha unchanged in every concurrent request (A `7f9a4b41…`, L/H
  `0ffe1abd…`).
- P: CED-on round 0 matched clean (`67e53bcd…` / `d4cf50ed…`); CED-on round 1 content
  `0fba4bc3…` also appears as CED-off round 0 content (`0fba4bc3…`); CED-off round 1 content
  `92c590b5…`. This is batched-prefill numerical/scheduling variance present with CED off too,
  not stale replay.
- Shared logprob hashes across arms: H round 0 `fc736e2c…` (both), H round 1 `b3828f79…` (both),
  A round 1 `006038b3…` (both). No crash or stuck state; final health on `:8011` was ok.

### Speed and slice-43 fix smoke on the fixed binary

| case | CED-on fixed | CED-off | old s44 CED-on |
|---|---:|---:|---:|
| A 6144 tok, max_tokens 1 cold | 1.4259 s, 4308.98 tok/s | 1.8893 s, 3251.97 tok/s | — |
| A 6144 tok, max_tokens 1 warm | 1.2739 s, 4823.10 tok/s | 1.7057 s, 3602.07 tok/s | — |
| A 6144 tok, max_tokens 3 | 1.2654 s, 4855.55 tok/s | 1.7352 s, 3540.82 tok/s | 1.2558 s, 4892.6 tok/s |
| F 17893 tok, max_tokens 3 | 4.1339 s, 4328.33 tok/s | 5.4702 s, 3270.99 tok/s | ~3.8–4.3 s (s44) |

The 6144-token prompt (A) and 17893-token prompt (F) output parity vs CED-off above smoke the
three slice-43 fixes on this binary: the rank guard (`m.aw == m.g.world`), the cut-layer `kvonly`
skip and the bounded `ctail` rows all execute on the CED long-prefill path; no crash, no failed
step. TP3 was not booted: slice 43 static guard keeps TP3 on the full `step()` (`m.aw !=
m.g.world`), and this window was bounded to TP4 plus the s44 repro.

## Gate

Command:

```text
cd /home/don/llms/research/harbor
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/45-ced-replay-fix --json
```

Result: `verdict: pass`, `status: passed`, digest `8af2ba709fa77829`; configure exit 0, build
exit 0 (1152 ms total on the already-built tree). Evidence:
`/home/don/llms/research/harbor/.harbor/evidence/2026-12-16T01-15-14-949Z-radiance-1214-hip-8af2ba709fa77829.json`.
`build/bin/radiance` present (24,756,120 bytes).

## Remaining audit follow-ups

- **DSpark stale taps:** `step_ced` still writes `L.tap` into `m.dsp.src` only for rows the
  running layer covers; layers above `ced_cut` only write band rows `[R0, R0+tail)`, leaving rows
  outside the band stale.
- **4k gate:** the split dispatch requires `batch->n_tok > 1024`; with 1024-token prefill chunks
  a 4096-token prompt never enters `step_ced` unless the chunk size is raised above 1024.
- **`wskip` validation:** `wskip = ((int64_t)wb->seqused_h[0] - T) / bs_w` in `step_ced` has no
  non-negative / `< block_table_pitch` check before rebasing the window block table.
- **CED tests:** `tests/` still has no `ced_replay`/`ced_cut`/`step_ced` or `rad_arch_pass_key`
  test for deepseek41; add unit tests for the unkeyed prefill predicate and pinned bounds cache.

## Live state

No `CURRENT`/freeze/config change was made. Daily restored and verified:

```text
CURRENT -> /home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-dspark-20261215
health  -> {"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
watchdog -> active (enabled)
answer check -> q1 OK / q2 391 PASS
pid 654505 exe /home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-dspark-20261215/radiance
```

## Artifacts

- Scratch probes/results: `/home/don/.hermes/profiles/harbor-abl/cache/scratch/s45/`
  (`probe45.py`, `fixon_*.json/out`, `fixoff_*.json/out`, `gate-45.json`)
- Arm logs: `/home/don/.hermes/profiles/harbor-abl/cache/scratch/s44/arm-45on.log`,
  `arm-45off.log`
- Gate JSON: `/home/don/.hermes/profiles/harbor-abl/cache/scratch/s45/gate-45.json`
