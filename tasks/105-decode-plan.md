# 105 — decode parity plan (host-only research slice)

**Status:** ready
**Size:** S · **Base:** `mac/metal` @ `8a90f573` · **Branch:** `night/105-decode-plan` · **Host-only: no ssh, no Mac, no serve.**

## What

The Mac daily cut needs **decode parity** as much as prefill: the sync battery puts Radiance
decode at ~18–52 tok/s by row (`29x37` 27.5, `haiku` 18.5, `17x23` 46.0, `hello` 23.0, `code`
50.7, `doc` 38.1; `predicted_per_second` in `~/.hermes/cache/scratch/mup13/{b7,s7}.json`) against
**TensorFold solo 94.8 tok/s**. Prefill is at 899 vs 981 and has a ladder; decode has none.

## Plan deliverable

Write `docs/plans/decode-parity.md`:

1. **Facts**: the decode numbers above, the 91c/95/96 profile findings (`~` dirs on the Mac are
   out of reach — use the committed reports: `docs/reports/91c-decode-profile.md`,
   `95-decode-profile.md`, `96-decode-profile-2.md`, `92*-decode-*.md`, plus
   `docs/reports/tf-metal-kernel-notes.md`; the 100–103 prefill reports are in
   `.worktrees/night/103-prefill-onechunk/docs/reports/`), and the decode-path code
   (`libr4d/r4d_ds41_*.metal`, `*_metal.mm`, `*_metal_rows.cpp`, `core/device/metal.cpp`,
   `core/runtime/*` decode loop).
2. **Where the decode step's time goes**, as far as the committed evidence already says
   (e.g. ~1,300 kernel launches a step; 8.2 µs/launch inside one command buffer, 15.3 µs
   separate buffers, 134 µs wait-each; MoE decode GEMV iq2/iq3 numbers; host embed; the NAX /
   mh4 attention row bench; the DSpark/spec-ON verify step), with what is still unknown.
3. **Ranked levers** toward 94.8 tok/s: expected gain (tok/s), effort (S/M/L), risk (drift,
   kernel name + kbench fixture, new Metal module), what evidence supports it.
4. **2–4 concrete slice drafts** (each: scope, files, bench, gate risk) — the next slice should
   be the cheapest one whose expected gain is real.

## Acceptance

- `docs/plans/decode-parity.md` committed and pushed (`fork night/105-decode-plan`); no code
  change, no gate needed (docs-only); Result in this file + one `MEMORY.md` line.
- No ssh / Mac commands in the slice (pure host research + source reading).

## Stretch

- If a lever is trivially provable off-line (a row bench script exists), say so — don't run it.
