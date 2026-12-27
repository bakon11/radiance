# rec155_embed_attn.rkb — case manifest

24-case fixture recorded by slice 155 for `embed_attn` (Metal `embed_attn_h64_bf16`): 12 M points
x the recorder's device/host duplicate pair. Format `RKB1` version 7, 1024 samples; source
`ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`; oracle `libref`; recorded `2026-12-27` on
the Mac build with

    rad-kbench --home build/radiance_home -m <model.rad> --op embed_attn \
        --max-tok 1521 --mm-max-patches 1521 --max-cases 1 --record rec155_embed_attn.rkb

94 166 bytes; sha256 `da412a97adc11a3cc19cbca9a3c83ee1dd10b7ae2cf8fa43e55fd7af658ac1df`.

## What it covers

`head_dim=64`, `gqa=1`, `causal=0`, `max_seqlen=1521`, `scale=0.125`, bf16, one segment
(`cu=[0, M]`), q/k/v/out `[M, 64]`, M swept 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1521.
libref's shape hook sizes the operands from `gqa * head_dim`, so the fixture is **one head
(H=1)**; the tower's H=16 width is exercised by the `:8020` image probe, not this fixture.

## Replay

    rad-kbench --home build/radiance_home \
        --fixture data/kbench_rows/rec155_embed_attn.rkb --all-rows \
        --coverage data/kbench_rows

**48 checked, 48 passed, 0 failed, worst rel_l2 = 1.702e-04** (24 cases, libr4d + libref).
Coverage rows: `embed_attn_h64_bf16` (libr4d), `ref_embed_attn` (libref).
