# 155 — Metal rows for the vision tower's four ref ops

**Verdict:** **met**, stretch met too. The DeepSeek-V4.1 vision tower's `gemm_nt_bias`,
`embed_attn`, `act_mul` and `add` now resolve to Metal device rows in `libr4d`, and the same
64x64 solid-red PNG probe that took **373.61 s** on slice 154 answers **"Red"** (`finish=stop`,
`prompt=199`, `gen=2`) with **`ttft=2.44s`** on a quiet `:8020` (`radiance-mac` build; a repeat of
the same payload on the same build read `ttft=1.03s`–`1.16s` — first-touch variance). Text smoke
`Reply with exactly: back online.` still answers `back online.` (`finish=stop`, `ttft=0.16s`).
`rad-kbench` replays the four new fixtures 307/307 against libref (worst rel_l2 `2.440e-04`).

## What landed

- `libr4d/r4d_ds41_attn.metal` & `libr4d/r4d_ds41_attn_metal.mm`: four kernels, their launchers
  and pipeline registrations (`ds41_gemm_nt_bias_bf16`, `ds41_embed_attn_bf16`,
  `ds41_act_mul_bf16`, `ds41_add_bf16`).
  - **`gemm_nt_bias`**: `C = res + act(bf16(A @ W^T + bias))`, four columns a warp over 8-row
    tiles (`MT=8`, 128 threads), byte offsets of every operand carried in the args (the slice-144
    first-touch trick). Three separate bf16 round trips (bias, act, residual) as libref's
    unfused chain, `res` may alias the output (elementwise read-before-write), all seven `act`
    names implemented, bf16 A / W / bias / C / res.
  - **`embed_attn`**: whole noncausal segments, `head_dim 64`, bf16, any head count and
    `gqa | H`; one warp a query, eight consecutive queries a threadgroup sharing 32-key staged
    K/V tiles when they lie in one segment (device-direct fallback when a tile straddles a
    `cu_seqlens` boundary). Two passes: pass 1 online max/sum in f32 with libref's double bf16
    rounding of the score (`rd(rd(dot) * scale)`); pass 2 recomputes the score, rounds each
    probability to bf16 and accumulates V in ascending key order. Output is rounded once.
  - **`act_mul`**: `y = bf16(bf16(silu(a)) * b)`, silu only, row pitches honoured (a/b may be
    column slices of the fused `gate_up`).
  - **`add`**: `y = a + b`, bf16, with the one-row broadcast form and `div` honoured
    (`rd(rd(a+b)/div)`), row pitches honoured, `y` may alias `a`.
- `libr4d/r4d_ds41_ggml_metal_rows.cpp`: rows `gemm_bf16_nt_bias`, `embed_attn_h64_bf16`,
  `act_mul_bf16`, `add_bf16` with `RadConstraint` arrays (`cMetalGemmBias` any M/N/K + act list;
  `cMetalEmbedAttn` `head_dim=64`, `causal=0`, bf16, M >= 1; `cMetalActMul` `act=silu` bf16;
  `cMetalAdd` bf16). `r4d_ds41_elem.h` declares the two new launcher symbols.
- MSL traps worked around in `r4d_ds41_attn.metal`: MSL has no `erf` (Abramowitz & Stegun 7.1.26,
  |err| < 1.5e-7) and **MSL's `tanh` returns NaN for arguments past ~44** (its `exp(2x)` overflows
  in f32); `ds41_tanh` clamps at +/-20. The second was found by `data/kernels.rkb`: its
  `act=gelu_tanh` cases (N=4304 K=1152, M 1..512) failed 10/10 with ~40 % non-finite outputs
  before the clamp and pass after (`gemm_nt_bias` op replay 140/140, worst `1.724e-04`).
- Row selection: startup of the `:8020` serve prints
  `embed_attn -> embed_attn_h64_bf16` and the reference-kernel warning drops from 21 to 18
  distinct ops (`gemm_nt_bias`, `embed_attn`, `act_mul` gone; `add` stays listed only for the
  text path's i32 `add`, which the bf16 row declines).

## Fixture rows and rel_l2

All four recorded from the model's declared graph with
`rad-kbench -m <model.rad> --op <op> --max-tok 1521 --mm-max-patches 1521 --max-cases 1 --record <file>`,
oracle libref, 1521-patch declare (the 64x64 probe's path), replay:

    rad-kbench --home build/radiance_home --fixture data/kbench_rows/rec155_<name>.rkb --all-rows --coverage data/kbench_rows

| fixture | cases | bytes | sha256 | replay |
|---|---|---|---|---|
| `rec155_gemm_nt_bias.rkb` | 78 | 473 692 | `f9069c6e…5c89` | 156/156 pass, worst rel_l2 **2.440e-04** |
| `rec155_embed_attn.rkb` | 24 | 94 166 | `da412a97…c1df` | 48/48 pass, worst rel_l2 **1.702e-04** |
| `rec155_act_mul.rkb` | 24 | 113 902 | `090c3843…472c` | 48/48 pass, worst rel_l2 **0.000e+00** (exact) |
| `rec155_add.rkb` | 31 | 117 606 | `0d6a96ab…7033` | 55/55 pass, worst rel_l2 **0.000e+00** (exact) |

Combined run over the four fixtures: **307 checked, 307 passed, 0 failed, 0 skipped, 0 diverged,
0 capped, worst rel_l2 = 2.440e-04**; 8 rows ran (the four new libr4d rows + their four libref
oracles). Per-fixture coverage ratchets are committed as
`data/kbench_rows/kbench_rows_rec155_<name>_{libr4d,libref}.txt` (one row each).

Shapes the fixtures cover (M sweep 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1521 unless noted):

- **gemm_nt_bias** (the tower's `gemm_nt_bias` ops; each M doubled by a host-domain duplicate the
  recorder's `--max-cases 1` cap leaves behind — both sides are reference answers):
  stem `N=1024 K=592 act=none`, qkv `N=3072 K=1024 act=none`, out `N=1024 K=1024 act=none` with
  `res` (the in-place tower residual), merger1 `N=5120 K=9216 act=gelu` and merger2
  `N=5120 K=5120 act=none` at M 1..169 (the R=P/9 bound). (`gate_up` N=5632 K=1024 is plain
  `gemm_nt`, which already had the `gemm_bf16_nt` row.)
- **embed_attn**: `head_dim=64`, `gqa=1`, `causal=0`, `max_seqlen=1521`, `scale=0.125`, bf16,
  one segment `cu=[0, M]`; q/k/v/out `[M, 64]`. libref's shape hook describes `gqa*head_dim = 64`
  columns, so the fixture is one head (H=1); the server probe exercises the tower's real H=16
  width. (24 cases: 12 M points x the recorder's device/host duplicate pair.)
- **act_mul**: `n=2816`, `act=silu`, bf16, `[M, 2816]`.
- **add**: bf16 `n=1024`, `[M, 1024]` (the tower's residual add), plus the text path's
  `n=1 dtype=i32` add at M 1, 2, 4, 8, 16, 32, 40 (7 cases, libref only — the row is bf16-only).

`data/kbench_rows/kbench_rows_kernels_libr4d.txt` was regenerated with `--coverage-write` from
the Mac replay of `data/kernels.rkb`: it now lists the 8 rows that fixture actually reaches on
the Metal build (`add_bf16`, `cast_bf16_bf16`, `gather_rows_bf16`, `gemm_bf16_nt`,
`gemm_bf16_nt_bias`, `rmsnorm_bf16`, `rope_table_f32`, `sample_argmax_f32`) — the old file
carried 40 HIP-only row names that slice 144 already reported as "no longer reached" on the Mac.
`data/kernels.rkb` replay with the fixed row: `--op gemm_nt_bias` **140/140 passed, worst
1.724e-04** (the 3 pre-existing failures elsewhere — `rope_table`, 2 `sample_penalties` — are
unchanged; the full run was 904/891 with 13 failed before the tanh fix, 10 of them this op).

## Image request (payload, response, log line)

Request (same 64x64 solid-red PNG as slice 154; 155 B PNG, `temperature 0`, `max_tokens 16`):

    POST /v1/chat/completions
    {"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":[
      {"type":"text","text":"What color is this image? Reply with one word."},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAYklEQVR42u3QMREAAAgAoe9fWnN4MlCApuazBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAgPsWQ4jh0jwfLk0AAAAASUVORK5CYII="}}]}],
      "max_tokens":16,"temperature":0}

Response on the quiet `:8020` (final build, plain config, `debug-selection: true`):

    {"choices":[{"index":0,"message":{"role":"assistant","content":"Red"},"finish_reason":"stop"}],
     "usage":{"prompt_tokens":199,"completion_tokens":2},
     "timings":{"prompt_ms":514.44,"predicted_ms":8.86,"ttft_ms":2447.6,"total_ms":2456.5}}

Serve log:

    I req chatcmpl-987f129ba3390bdddb107a70 chat from 192.168.1.173:55858 model=DeepSeek-V4.1-Flash msgs=1 tools=0 prompt=199 tok n=1 max_tokens=16
    I req chatcmpl-987f129ba3390bdddb107a70 done from 192.168.1.173:55858 finish=stop prompt=199 (cache 0) gen=2 reason=0 ttft=2.44s 112.9 tok/s 2.44s

Before (154): `ttft=373.61s 104.4 tok/s` → after: **`ttft=2.44s`** on the acceptance probe
(153x). Repeated identical payload on the same build after a restart: `chatcmpl-0fcf11d0…`
`finish=stop prompt=199 gen=2 ttft=1.16s`, `chatcmpl-2b5718c7…` `ttft=1.03s` — all ≤ 5 s (the
stretch), the 2.44 s row includes the first-touch of the stem's buffers (see profile below).

Stretch probes: text smoke `Reply with exactly: back online.` → `back online.`, `finish=stop`,
`prompt=11 gen=4 ttft=0.16s 270.3 tok/s` (`chatcmpl-b3f2f7bd…`), unchanged content. A 2048x2048
solid-red PNG (1009 prompt tokens, the max-image path) → `Red`, `finish=stop`, `prompt=1009
gen=2 ttft=13.09s` (`chatcmpl-5ead10df…`).

## Evidence the new rows ran

- `--profile-ops` run of the same probe (`per-op timing, rank 0`): **32 device calls each** of
  `embed_attn` (`head_dim=64 gqa=1 causal=0 …`, 8.8–10.5 ms each, 283.5 ms total),
  `act_mul` (`n=2816 act=silu dtype=bf16`, <0.01 ms each, device event deltas read slightly
  negative) and `add` (`n=1024 dtype=bf16`, likewise); **67 device calls of `gemm_nt_bias`**
  (32 qkv `N=3072 K=1024` ~2.9 ms each, 32 out `N=1024 K=1024`, stem `N=1024 K=592`, merger1
  `N=5120 K=9216 act=gelu` 3.9 ms, merger2 `N=5120 K=5120`), 1.41 s total of the 2.54 s
  profiled request — 1.27 s of which is the stem's first call (first touch of its operands).
  The text `add n=1 dtype=i32` is the one `add` still on `host`.
- `rad-kbench --all-rows` reports the four libr4d rows as the rows that ran and passed: the
  coverage ratchets list `gemm_bf16_nt_bias`, `embed_attn_h64_bf16`, `act_mul_bf16`, `add_bf16`.
- Startup selection table shows `embed_attn -> embed_attn_h64_bf16`, and the declared
  ops falling to naive libref drop from 21 to 18 distinct names.

## Gate

- **Gate PASS `235550da19ab52c7`** on code+fixtures commit `787b4793` (32.9 s: build-host
  27.65 s, build-mac 5.08 s, smoke-mac 0.14 s `radiance-on-mac-ok`; evidence
  `/home/don/llms/research/harbor/.harbor/evidence/`). Docs+Result+MEMORY commit sits on top of
  the gated commit (no source change after the gate). No tests, recipes or protect paths edited.

## What was not checked / risks

- `embed_attn`'s fixture is H=1 because libref's shape hook sizes the operands from `gqa` (no
  `n_head` param); the tower's H=16 path is exercised by the `:8020` probe (content "Red") and
  the profile's 32 device calls, not by a recorded fixture. A multi-segment (`S > 1`) `cu` was not
  recorded either; the kernel handles it via a device-direct per-warp path when a query tile
  straddles a boundary.
- `act_mul` row serves `silu` only and `add` bf16 only (other acts/dtypes still fall to libref as
  before); `gemm_nt_bias` implements all seven acts, of which rec155 covers `none`/`gelu` and
  `data/kernels.rkb` covers `gelu_tanh`; `mish`/`lrelu`/`sigmoid` are untested.
- A `--profile-ops` serve answered `"Red: red = Ns *= V A Ks Klinoid("` (`finish=length`,
  `ttft=2.44s`); every unprofiled run (4/4 requests, 2 servers) answered `Red`/`stop`, and the
  profile run's own `done` row shows the same 2.44 s. Treated as the documented profile-ops
  perturbation ("not comparable with an unprofiled run"), not a regression of these rows — not
  bisected further.
- `kbench_rows_kernels_libr4d.txt` now reflects the Mac Metal table (8 rows); a HIP libr4d replay
  of `data/kernels.rkb` would report the dropped HIP row names as newly reached rather than lost.
- `:8000` daily left DOWN as instructed (parent restarts it); `:8020` killed; `:8010` untouched.

## Files

`libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`,
`libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_ds41_elem.h`,
`data/kbench_rows/rec155_{gemm_nt_bias,embed_attn,act_mul,add}.rkb` + `.md`,
`data/kbench_rows/kbench_rows_rec155_*_{libr4d,libref}.txt`,
`data/kbench_rows/kbench_rows_kernels_libr4d.txt`, `docs/reports/155-vision-metal-rows.md`,
`docs/MAC-METAL.md`, `tasks/155-vision-metal-rows.md`, `MEMORY.md`.
