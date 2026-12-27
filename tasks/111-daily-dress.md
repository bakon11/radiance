# 111 — daily dress rehearsal + switch: Radiance Metal on `:8000`

**Status:** ready
**Size:** M (ops) · **Base:** `mac/metal` @ `5df6be78` · **Branch:** `night/111-daily-dress`
**Deadline: report + push by 05:30 CST** — switch attempted between 03:00 and 05:00; rollback ready.

## What

The whole point of the Mac/Metal line: replace **TensorFold `:8000`** on the Mac with
**Radiance Metal** as the daily server. Tonight is the cut.

- Serve config: `deploy/mac/mac-daily.yaml`; runner: `scripts/mac/serve-mac-daily.sh [PORT]`
  (substitutes the port; binary default `~/ai/src/radiance-mac/build/bin/radiance`).
- TF today: launchd job `local.tensorfold`, API key file `~/ai/secrets/omlx_api_key`, Hermes
  custom provider **M5Studio** (`http://192.168.1.165:8000/v1`, models
  `DeepSeek-V4.1-Flash-1214-mlx` / `DeepSeek-V4.1-Flash-1214-abliterated-release`, key env
  `HERMES_CUSTOM_192_168_1_165_8000_32010F45_API_KEY` on the host).
- AMD daily `:8010` stays the Hermes primary; `:8000` is the secondary — a break there is
  visible, a long break is not fatal (chain: `:8010` → `:8000` → refuseless).

## Rehearsal (on `:8021`, before any switch — current build)

1. Start `scripts/mac/serve-mac-daily.sh 8021` (with the daily config; TF stays up for now) and
   check: `/v1/models` (what model ids it reports), a non-stream and a **streaming (SSE)** chat
   completion, `temperature 0`, the API-key requirement (does it accept the TF `omlx_api_key`?
   if not, what flag/key does radiance serve want — see `radiance serve --help`).
2. **Bind address**: the config says `host: 127.0.0.1` — Hermes talks to `192.168.1.165:8000`.
   The switch needs `host: 0.0.0.0` (AMD daily does this) — change `deploy/mac/mac-daily.yaml`.
3. **Model id**: Hermes's M5Studio provider sends `DeepSeek-V4.1-Flash-1214-mlx` (or the
   release name). Radiance reports `DeepSeek-V4.1-Flash` from the `models:` key — make the
   names line up (alias in the yaml if it supports one, else `hermes config set` on the host;
   prefer a repo-side alias so config stays in git). Say which you did.
4. Tools: send one chat with a small `tools:` array (OpenAI format) — does Radiance's DS41 chat
   template handle tool calls? (Hermes subagents use tools.) Report yes/no, don't block on it.
5. Concurrency: 2 simultaneous chats. Long context: a quick needle/sanity prompt at 16–32K (use
   an existing needle harness if you find one; else a repeated-token prompt + answer check).
6. Kill `:8021` serve.

## Switch (only if 1–3 pass)

7. Stop TF: `launchctl bootout` (or disable) the `local.tensorfold` job; confirm `:8000` port
   free; note how to bring it back (rollback).
8. Start Radiance serve on `:8000` with the daily config (0.0.0.0, key OK, model id OK).
   Make it persistent the same way TF was (a LaunchAgent `local.radiance.mac` KeepAlive, or the
   script in a `nohup`/launchd — your call; record what you chose + the exact rollback command
   that restores TF in `docs/reports/111-daily-dress.md`).
9. Verify from the **host** (not just loopback): `curl http://192.168.1.165:8000/v1/models`
   and a chat completion with the M5Studio model name + key env. Check `:8010` still fine.
10. If anything fails: rollback (bootout Radiance, bootstrap `local.tensorfold`), state exactly
    what failed in the report.

## Acceptance

- `docs/reports/111-daily-dress.md`: rehearsal results table, what was changed (yaml/alias/
  launchd/Hermes config — commit repo-side changes; host `hermes config` change noted), the
  switch result (on/rolled back), rollback command, and measured decode/prefill at the daily
  config if a row was cheap. Gate if repo code/config touched; Result + `MEMORY.md` line;
  push fork `night/111-daily-dress`; no merge (the parent merges).
- Don't break `:8010` (AMD daily). Don't leave `:8020`/`:8021` serves up.
- If you cannot switch for a concrete reason, the rehearsal table + the blocker IS the result.

## Constraints

- Mac ssh: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`; TF stop/restore
  handle in `docs/reports/104-doc-drift.md` (TF = pid via launchd `local.tensorfold`; `kill -9`
  → it restarts in ~6 s → `kill -STOP` to park it before it wires memory).
- Hermes host config: `hermes config get|set custom_providers...` (do NOT change the provider's
  base_url/key unless the switch needs it; the model list can add the Radiance id).
- Time-box: switch by 05:00 CST; buffer 05:00–06:00.
