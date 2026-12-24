# 111 — daily dress: Radiance Metal on `:8000` (rehearsal + switch)

**Result:** **switched** — `:8000` now serves Radiance Metal (`0.0.0.0`, key required, M5Studio
model ids aliased, /v1/models + chat verified from the host); `/v1/models` 200 from
`192.168.1.165:8000`, no key 401, `:8010` AMD daily 200, `:8020/:8021` free. TF `local.tensorfold`
is **parked** (`kill -9` old → `kill -STOP` respawn pid 44928, state `Ts`, RSS 129 MiB) because
`hlabs1` has no sudo (`launchctl bootout system/local.tensorfold` → Operation not permitted);
Radiance runs under a `nohup` supervisor loop (`serve-mac-daily.sh 8000`, pid 44943/44952;
`local.radiance.mac.plist` committed, not loadable headless). Gate
**`3c598e1e7dcd8608` PASS** on `46999389`. No merge. Rollback: kill supervisor + radiance,
`kill -CONT` parked TF (below). Post-reboot TF returns as the boot daemon (safe fallback).

## Rehearsal (`:8021`, radio `radiance 2.13.0` Mac binary, TF `:8000` up)

Note: the rehearsal started before this slice's gate; the Mac binary then was the 110-branch
build installed at 00:41 (`host-site execution: 6 ... moe_scatter_inv, moe_gather_inv` in its
log). The gate's `build-mac` then rebuilt `~/ai/src/radiance-mac/build/bin/radiance` from this
branch's base (106, `5df6be78`; log: `4`), which is what the switch now runs — re-verified after
the switch (host chat 28 tok/s, code decode 51.6 tok/s, doc prefill 738.6 tok/s).

Two starts with `scripts/mac/serve-mac-daily.sh 8021`: the stock config first (loopback, no
key), then the final config (`host: 0.0.0.0`, `api-key-env: RADIANCE_API_KEY`,
`aliases`). `--help` confirms `--api-key` / `--api-key-env` and per-model `aliases:`;
the key env was fed from `~/ai/secrets/omlx_api_key` (sha256 prefix `111af72f0f26`, matches
the host's `HERMES_CUSTOM_192_168_1_165_8000_32010F45_API_KEY`).

| check | result |
|---|---|
| `/v1/models` stock config | `["DeepSeek-V4.1-Flash"]` |
| key — stock (no `api-key-env`) | any/no bearer accepted (200) |
| key — final (TF `omlx_api_key`) | no key **401**, wrong key **401**, TF key **200** |
| `/v1/models` ids — final (from host `192.168.1.165:8021`) | `DeepSeek-V4.1-Flash`, `DeepSeek-V4.1-Flash-1214-mlx`, `DeepSeek-V4.1-Flash-1214-abliterated-release` |
| non-stream chat, `temperature: 0`, `DeepSeek-V4.1-Flash-1214-mlx` | 200 `1073` (29×37); `model` echoed `DeepSeek-V4.1-Flash-1214-mlx` |
| release-name alias chat | 200 `391` (17×23) |
| SSE stream (`stream: true`) | 200, `data:` chunks `1, 2, 3, 4, 5`, `[DONE]` |
| tools (OpenAI `tools` array, `tool_choice: auto`) | **yes** — `finish_reason: tool_calls`, `get_weather{"city":"Paris"}` |
| 2 simultaneous chats | both 200 `1073`, total 1.30 s (`prompt_ms` 529.7 / 443.4, `pred_ms` 316.9 / 530.0) |
| long context 13,178 tok needle (TF up, memory-tight) | 200 `ZEBRA-7419`; prefill 14,383.8 ms = **916.2 tok/s**; 7 gen 622.8 ms |
| bind `0.0.0.0` | from host `192.168.1.165:8021` 200 |

Timings on `:8021` were with TF resident (memory pressure: 19-tok prompt 2.4 s cold, 0.5 s hot).

## What changed

- `deploy/mac/mac-daily.yaml`: `host: 0.0.0.0`; `api-key-env: RADIANCE_API_KEY`; model
  `aliases: [DeepSeek-V4.1-Flash-1214-mlx, DeepSeek-V4.1-Flash-1214-abliterated-release]`.
- `scripts/mac/serve-mac-daily.sh`: exports `RADIANCE_API_KEY` from
  `~/ai/secrets/omlx_api_key` when unset; `mktemp` template `...XXXXXX` (macOS needs the Xs
  last — the old `.XXXXXX.yaml` was not randomised and the second start failed `File exists`,
  which would break a KeepAlive restart).
- `deploy/mac/local.radiance.mac.plist`: `local.radiance.mac` LaunchAgent (KeepAlive,
  `serve-mac-daily.sh 8000`), committed for a host with a user/GUI launchd domain.
- No host `hermes config` change: M5Studio's `model:` is already
  `DeepSeek-V4.1-Flash-1214-mlx`, now served as an alias; `-abliterated-release` also listed.

## Switch (02:56–02:58 CST)

1. **Park TF** (`02:56:50`): `kill -9 43372` (old `tensorfold-dsv41`) → launchd respawned
   **44928** → `kill -STOP 44928` before it loaded (`Ts`, RSS 129 MiB); `:8000` free; pid saved
   `~/m111/tf_parked.pid`. Then two `~/m94/demote_touch.py 220` passes (10.7 s / 8.5 s) to
   clear the old wired window (without this, `already held` stays ~279 GiB and decode is
   0.3–0.5 tok/s; measured in the dry run).
2. **Start Radiance** (`02:57:00`): `nohup` supervisor loop
   `while :; do /Users/hlabs1/ai/src/radiance-mac/scripts/mac/serve-mac-daily.sh 8000 >> ~/ai/logs/radiance-mac.log 2>&1; sleep 5; done`
   (pid 44943; radiance pid 44952). Ready **02:57:39** — loaded on card 0 in 19.1 s, holding
   157.64 GiB a card; `already held 141.91 GiB`, `elastic 342.93 GiB`; listening on `0.0.0.0:8000`.
3. **Verify from the host** (`192.168.1.173`, key `HERMES_CUSTOM_192_168_1_165_8000_32010F45_API_KEY`):
   - `curl http://192.168.1.165:8000/v1/models` + bearer → **200**, ids
     `DeepSeek-V4.1-Flash`, `DeepSeek-V4.1-Flash-1214-mlx`, `DeepSeek-V4.1-Flash-1214-abliterated-release`;
     no key → **401**.
   - chat `model=DeepSeek-V4.1-Flash-1214-mlx`, `temperature: 0` → **200 `1073`** (29×37);
     prompt 19 tok 1842.9 ms (cold), 3 gen 71.3 ms (28.0 tok/s, draft 5/1).
   - chat `model=DeepSeek-V4.1-Flash-1214-abliterated-release` → **200 `391`** (17×23).
   - `:8010` AMD daily → **200**; Mac `:8020/:8021` free; `:8000` listener is
     `radiance` 44952; TF 44928 `Ts`.
4. **Quiet row** (daily config, Mac loopback, `vllm:num_requests_running` 0 before/after):
   - 2337-tok doc prefill **3164.2 ms = 738.6 tok/s** (repeat 3978.5 ms = 587.4)
   - 128-tok code decode **2459.4 ms = 51.6 tok/s** (draft 160/96)
   - 64-tok doc decode **1955.3 ms = 32.2 tok/s** (draft 120/39)
   - 19-tok prompt 1842.9 ms cold then 71.3 ms for 3 tokens; second 19-tok prompt 0.31 s.
   (Slower than the 106 quiet battery's 901–943 tok/s doc prefill: first requests after a
   fresh load, no warmup; recorded as measured.)

## Rollback

```bash
ssh -i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165 '
  kill $(cat ~/m111/radiance_sup.pid) 2>/dev/null
  kill $(pgrep -x radiance) 2>/dev/null ; sleep 1; kill -9 $(pgrep -x radiance) 2>/dev/null
  kill -CONT $(cat ~/m111/tf_parked.pid)      # or: kill -CONT $(pgrep -x tensorfold-dsv41)'
```

TF is the same launchd job (`local.tensorfold`, KeepAlive): if the parked pid is gone, its
next KeepAlive start brings it back on `:8000` (`/v1/models` 401 without key, 200 with key).
`sudo launchctl bootout system/local.tensorfold` restores it instantly but needs root.

## Risks / open items

- **No sudo on the Mac** (`hlabs1`): `launchctl bootout|disable system/local.tensorfold` both
  fail `Operation not permitted` (`sudo -n` needs a password). TF is therefore **parked**
  (`kill -9` the old pid → `kill -STOP` the respawn before it loads/binds) and stays stopped;
  `local.tensorfold.plist` remains installed. **After a reboot TF starts at boot and takes
  `:8000` again** (safe fallback), and the nohup Radiance loop does not start. To make the cut
  permanent: `sudo launchctl bootout system/local.tensorfold`, move its plist aside, and load
  `deploy/mac/local.radiance.mac.plist`.
- **User LaunchAgent could not be loaded headless**: no GUI/console login (console owner root,
  `launchctl print gui/501` fails, `bootstrap user/501` EIO, `launchctl load` aborts). The live
  persistence is a `nohup` supervisor loop (`while :; do serve-mac-daily.sh 8000; sleep 5; done`)
  writing `/Users/hlabs1/ai/logs/radiance-mac.log`; it survives ssh logout but not reboot.
- **Demote before serve:** after killing TF, macOS keeps ~279 GiB `already held`; starting
  Radiance then gives only 205 GiB elastic, the 285 GB model's expert pages fall to SSD and
  decode is 0.3–0.5 tok/s. Two `~/m94/demote_touch.py 220` passes drop `already held` to
  9.93 GiB (`elastic 474.92 GiB`) and restore normal speed. The switch script does this.
- `/v1/models` aliases now advertise `DeepSeek-V4.1-Flash-1214-abliterated-release`; other LAN
  clients (`192.168.1.215`, `192.168.1.133`) send 939-token chats to it (seen during the dry
  run) — they are fine once the memory window is clean.
