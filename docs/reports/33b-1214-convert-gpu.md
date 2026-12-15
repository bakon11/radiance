# 33b — 1214 conversion on GPU (resume partial)

**Kickoff brief**

Task as understood: resume the partial DeepSeek-V4.1-Flash-1214 conversion left by slice 33
(`ds41-1214-iq2xxs-iq3xxs36-39.rad.part`, 42 GiB allocated / 266 GiB apparent, journal with 4
DONE large weights) using the GPU quantiser path on all four R9700 cards, without `--cpu`, with
explicit `--resume`, and with the same inputs as slice 33. Monitor in tmux/background with a log
until exit (no 570 s timeout), record the exact exit status and log tail, then verify the final
`.rad`, run `rad-info -v`, record size/hashes/counts, restore the `ds41-29hybrid-20261214` daily
on `:8010`, start `serve-watchdog.timer`, and verify health without changing `CURRENT` or
promoting 1214.

Plan:

1. Confirm the partial output, its `.part.journal`, the inputs, and that all four cards are free
   and the daily/watchdog are down.
2. Run `rad-convert --resume --gpus 0,1,2,3` (no `--cpu`) on the existing `.rad.part` output with
   the slice 33 inputs, writing `/tmp/rad-convert-1214-gpu.log`, and wait for exit.
3. Rename `.rad.part` to `.rad` after exit 0 if the tool leaves the `.part` name, then run
   `rad-info -v` and record size, hashes, and counts.
4. Restore `ds41-29hybrid-20261214`, start `serve-watchdog.timer`, verify `:8010/health` and
   `CURRENT`, append durable notes to `MEMORY.md`, and commit this report.

Acceptance: this report quotes the exact `rad-convert` command with `--gpus 0,1,2,3`, the exit
status, output size, `rad-info -v`, and the `--resume` journal behavior; the output exists at
`/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad`; `:8010` is restored
on `ds41-29hybrid-20261214`, health passes, and the watchdog is active.
