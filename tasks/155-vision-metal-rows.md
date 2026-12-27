# 155 — Metal rows for the vision tower's four ref ops (embed_attn, gemm_nt_bias, act_mul, add)

**Status:** merged · **Size:** M · **Base:** `mac/metal` @ `6e00386b` (main == mac/metal, Radiance 2.13.0 + Metal RC2) · **Branch:** `night/155-vision-metal-rows` (tip `f3ae9dcd`, review `night-155-vision-metal-rows-1798405319598.json` verdict merge, merged into `main`/`mac/metal` at `f3ae9dcd`; gate PASS `3ca90ab9a5555e14`)

## What

Slice 154 turned the vision tower on for the Mac daily (`RAD_WITH_FFMPEG`), and one real image
request answered "Red", but its TTFT was **373.61 s** on a 64×64 PNG. Reason (154 report, `docs/reports/154-vision-tower.md`):
the tower's 32 blocks issue four ops that have no Metal rows and fall to naive libref via
`debug-accept-reference-kernels: true`:

- `gemm_nt_bias` (bf16, `act` none, bf16 bias, optional `res` operand: `C = res + A@W^T + bias`) —
  `arch/deepseek41/ds41_vision.h`: stem (`M ≤ P, N=1024, K=592`), per-block qkv (`N=3072, K=1024`),
  out (`N=1024, K=1024`, with `res = x`, written back to `x`), block down is plain `gemm_nt`
  (has a Metal row already), merger1 (`N=5120, K=9216`, `M ≤ R = P/9`), merger2 (`N=5120, K=5120`).
- `embed_attn` (bf16, `head_dim 64`, `n_head 16`, `gqa 1`, `causal 0`, `max_seqlen 16380`,
  `scale 0.125`): `qkv [M, 3*1024] -> att [M, 1024]`, full bidirectional attention over one image,
  no mask. `M` up to 16380 patches (1521 for the 64×64 probe's 546×546 upsample).
- `act_mul` (`act: silu`, bf16, `n = 2816`): `gu [M, 2*ff] -> ffn [M, ff]`, silu(gate) * up.
- `add` (bf16, `n = 1024`): `x = x + o`, `M ≤ 16380`.

Geometry is fixed by `vision_config`: 32 blocks, width 1024 (16 heads × 64), SwiGLU 2816,
patch 14, `patch_dim` padded to 592, merge 3 (mm 9), embd 5120. Do not hard-code numbers; the
ops' params carry M/N/K/head_dim/n_head.

**Goal: Metal device rows for these four ops (kernels in a `.metal` file, launchers in the Metal
`.mm` files, rows in `libr4d/r4d_ds41_ggml_metal_rows.cpp` / an `.inc` if shared), registered so
the engine picks them, so the whole tower runs on the Metal backend; the 64×64-PNG image request
TTFT drops from 373.61 s to seconds. libref stays the oracle.**

## Reference and rows

- Oracles: `libref/ref_gemm.cpp` `ref_gemm_nt_bias`, `libref/ref_pixtral.cpp` `ref_embed_attn`,
  `libref/ref_elementwise.cpp` (`act_mul`, `add`), shapes in `libref/ref_shapes.cpp`.
- Metal rows already exist for `gemm_nt` (`gemm_bf16_nt`, one simdgroup a column — a decode-height
  form; check its speed at M=1521 before reusing it for `gemm_nt_bias`), `rmsnorm`, `cast`,
  `fill`, `gather_rows`, `ds41_vit_rope2d`/`ds41_pack3x3`/`ds41_span_rows`
  (`libr4d/r4d_ds41_attn.metal` / `r4d_ds41_attn_metal.mm`), dense f32 `ds_nax_gemm_nt_f32`
  (slice 148, Metal 4 tensor ops, `libr4d/r4d_ds41_dense.metal`).
- Row entries are positional `RadKernelInfo`; Metal-only rows live in
  `libr4d/r4d_ds41_ggml_metal_rows.cpp` with a `RadConstraint` array (see `gemm_bf16_nt`,
  `cMetalGemmNt`). Rows in `r4d_ds41_*.inc` are shared with the HIP `libr4d/r4d_rows.cpp`, so
  don't add Metal-only symbols there unless the HIP build also defines them.
- A new kernel pipeline name must be registered in the `.mm`'s pipeline list (see
  `r4d_ds41_attn_metal.mm:142` for the per-file kernel name list) or it never compiles/loads.

## Acceptance

- Metal rows for `gemm_nt_bias`, `embed_attn`, `act_mul`, `add` are registered and the tower uses
  them: an image request on a quiet `:8020` (same 64×64 red PNG shape as 154, `max_tokens 16`,
  temperature 0) answers **"Red"**, `finish=stop`, and its `ttft` is **≤ 30 s** (154 measured
  373.61 s). Text smoke `Reply with exactly: back online.` still answers unchanged.
- Each new row has a committed kbench fixture that runs it and compares against libref, quoted
  with worst rel_l2 and the replay command (`rad-kbench --home build/radiance_home --fixture
  data/kbench_rows/rec155_*.rkb --all-rows --coverage data/kbench_rows`); report says which ops
  and shapes the fixture covers.
- Gate PASS on the pushed tip (`bun /home/don/llms/research/harbor/workflow/src/cli.ts gate
  radiance-mac --repo <worktree>`, the same command that this branch's baseline gate ran).
- Report `docs/reports/155-vision-metal-rows.md` with: kernels/rows added, fixture rows and
  rel_l2, the image request payload/response/log line (ttft before/after), evidence that the new
  rows actually ran, what was not checked; Result section in this file; one `MEMORY.md` line.
- Gate the final commit where the edited tests run; cite its digest as the final gate. Push only
  `fork night/155-vision-metal-rows` (its own terminal call, no `-f` token anywhere on that line).
  **No merge.**

## Files (bounded — whichever survive)

- `libr4d/r4d_ds41_attn.metal` / `libr4d/r4d_ds41_attn_metal.mm` and/or
  `libr4d/r4d_ds41_ggml.metal` / `r4d_ds41_ggml_metal.mm` / `r4d_ds41_dense.metal` (kernels +
  launchers), `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_ds41_elem.h` (launcher decls if
  the row filter list needs it)
- `data/kbench_rows/rec155_*.rkb` + `rec155_*.md`, `data/kbench_rows/kbench_rows_kernels_libr4d.txt`
  (coverage ratchet regenerated with `--coverage-write`), `data/kbench_rows/kbench_rows_kernels_libref.txt`
  if libref rows change
- `docs/reports/155-vision-metal-rows.md`, `docs/MAC-METAL.md` (latency note only if touched),
  `tasks/155-vision-metal-rows.md`, `MEMORY.md`

## Stretch (not acceptance)

- Image TTFT < 5 s on the same probe; a 2048×2048 image (16380 patches) timing quoted.
- Rows registered but not reachable via the tower (e.g. f32 `gemm_nt_bias`) only if trivially free.

## Harness

- **Mac daily `:8000` is DOWN (parent stopped it before the baseline gate). KEEP IT DOWN.** Do not
  restart `:8000`; the parent restarts it after this slice. Never run two engines on the Mac.
- Mac build tree is the shared `~/ai/src/radiance-mac`; `scripts/mac/mac-build.sh` rsyncs
  `--delete` into it from your worktree and builds there. `RAD_WITH_FFMPEG=AUTO` is the default and
  `~/ff` already exists (154).
- Serve `:8020`: `sed -E 's/^([[:space:]]*)port: [0-9]+/\1port: 8020/' deploy/mac/mac-daily.yaml >
  /tmp/h155.yaml` (fix the `radiance-home:` line to the shared tree's `build/radiance_home` if it
  doesn't match), then `RADIANCE_HOME=$PWD/build/radiance_home build/bin/radiance --config
  /tmp/h155.yaml &`, poll `http://127.0.0.1:8020/v1/models` for 200 (load can take 20–60 s after a
  rebuild; `already held` in the log explains a slow one), kill by recorded PID when done.
- Image probe (154 payload; 64×64 red PNG → the 546×546/1521-patch path):
  `curl -s http://127.0.0.1:8020/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":[{"type":"text","text":"What color is this image? Reply with one word."},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAYklEQVR42u3QMREAAAgAoe9fWnN4MlCApuazBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAgPsWQ4jh0jwfLk0AAAAASUVORK5CYII="}}]}],"max_tokens":16,"temperature":0}'`
  and read the `done` line in the serve log (`ttft=…`).
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture data/kbench_rows/<f>.rkb
  --all-rows --coverage data/kbench_rows` (record fixtures with `-m <model.rad> --op <op>
  --max-tok N --max-cases 1 --record data/kbench_rows/rec155_<name>.rkb`, oracle libref; model
  `/Users/hlabs1/ai/models/radiance-ds41/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`).
- Baseline gate: the parent started `verify.ts --recipe radiance-mac --repo <this worktree>` on the
  base tip `6e00386b` before dispatching you; its JSON lands at
  `/home/don/.hermes/cache/scratch/h155_baseline_gate.json` and the log at
  `/home/don/.hermes/cache/scratch/h155_baseline_gate.log`. **Wait for that file to exist and show
  a pass (cheap host reads meanwhile; do not build, rsync or touch the Mac before it is there).**
  If it shows a failure, stop and report it (do not fix the base).
- Gate env (from the worktree root): `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1
  CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun
  /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD"`. If the
  first gate fails only `text_test`/`quant_test`/`recipe_test` (ccache `__FILE__` trap), rebuild
  those objects with `CCACHE_DISABLE=1` and re-gate — do not edit tests.
- Commit early and often on `night/155-vision-metal-rows`; push that branch to `fork` with askpass
  as its own call (`GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git
  push -u fork night/155-vision-metal-rows`), verify `git ls-remote fork refs/heads/night/155-vision-metal-rows`.
- Host box: `~/llms/models/research/radiance-mac/.worktrees/night/155-vision-metal-rows`; host
  build `./build.sh --no-hip -b build-host` as the gate does. Do not touch `:8010` (AMD daily).

## Result (155)

- **Met (+stretch):** Metal device rows for `gemm_nt_bias`, `embed_attn`, `act_mul` and `add` are
  registered in `libr4d` (`r4d_ds41_attn.metal` / `r4d_ds41_attn_metal.mm` /
  `r4d_ds41_ggml_metal_rows.cpp`; `r4d_ds41_elem.h` declarations). On a quiet `:8020` (built from
  this branch, `radiance-mac`), the same 64x64 red PNG probe as 154 answers **"Red"**,
  `finish=stop`, `prompt=199 gen=2 reason=0 ttft=2.44s 112.9 tok/s` (**was 373.61 s**; repeated
  identical payload `ttft=1.03–1.16s`) — stretch <5 s met. Text smoke `Reply with exactly: back
  online.` → `back online.`, `finish=stop`, `ttft=0.16s`, unchanged. 2048x2048 red PNG (1009
  prompt tokens) → `Red`, `finish=stop`, `ttft=13.09s` (stretch quote).
- **Evidence:** `--profile-ops` probe shows 32 device calls each of `embed_attn` (~8.8 ms each,
  283.5 ms), `act_mul`, `add n=1024 bf16` and 67 device `gemm_nt_bias` (stem 1269.9 ms
  first-touch, 32 qkv ~2.9 ms, 32 out, merger1 3.9 ms, merger2); startup selection lists
  `embed_attn -> embed_attn_h64_bf16`, ref-op warning 21→18 distinct ops (i32 text `add` stays
  ref). MSL has no `erf` (A&S 7.1.26 used) and its `tanh` NaNs past |x|~44 (clamped at 20; fixed
  10 `gelu_tanh` failures in `data/kernels.rkb`, now op replay 140/140, worst 1.724e-04).
- **Fixtures:** `data/kbench_rows/rec155_{gemm_nt_bias,embed_attn,act_mul,add}.rkb` (+ `.md`
  manifests + per-fixture `kbench_rows_rec155_*_{libr4d,libref}.txt` + regenerated
  `kbench_rows_kernels_libr4d.txt`), recorded from the model's graph at `--max-tok 1521
  --mm-max-patches 1521 --max-cases 1`; replay `rad-kbench --home build/radiance_home --fixture
  data/kbench_rows/rec155_<name>.rkb --all-rows --coverage data/kbench_rows`: **gemm_nt_bias
  156/156 worst 2.440e-04; embed_attn 48/48 1.702e-04; act_mul 48/48 exact; add 55/55 exact**
  (combined 307/307, worst 2.440e-04). Shapes listed in the report; `embed_attn` fixture is H=1
  (libref shape hook uses `gqa*head_dim`), H=16 covered by the serve probe/profile.
- **Gate:** PASS **`235550da19ab52c7`** on code+fixtures commit `787b4793` (build-host 27.7 s,
  build-mac 5.1 s, smoke-mac 0.14 s; docs+Result+MEMORY commit on top, no source change after
  gate). No tests/recipes/protect paths edited.
- **Mac state:** `:8000` left DOWN, `:8020` killed, `:8010` untouched; report
  `docs/reports/155-vision-metal-rows.md`; fork `night/155-vision-metal-rows`; no merge.
- **Not checked:** multi-segment `embed_attn` `cu` (kernel has a device-direct fallback);
  `act_mul` non-silu acts and `add` non-bf16 fall to libref (row constraints); `gemm_nt_bias`
  mish/lrelu/sigmoid acts untested; a `--profile-ops` serve answered garbled content
  (`Red: red = …`, `finish=length`) while every unprofiled run gave `Red`/`stop` — treated as the
  documented profile-ops perturbation, not bisected.
