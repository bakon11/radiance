# 144 — the coupled-verify step is 3.6 s: `dspark.fc` bf16 gemm_nt + host `sample_topk`

**Status:** done · **Size:** M · **Base:** `mac/metal` @ `8879399b` · **Branch:** `night/144-dspark-verify-ops`

## The bug (measured, profiled, reproducible)

Live `:8000` with the `.173` Hermes chat (a request with `reasoning_effort: "max"` + 26 tools,
358 messages, prompt ~177k, `stream_options.include_usage`) decodes at **0.3 tok/s, 3.3–4.4 s/step**.
A synthetic 172k chat with the same message/tool shape WITHOUT the `reasoning_effort`/`reasoning_content`
fields on `:8020` (same binary, same `deploy/mac/mac-daily.yaml`) decodes at **0.05 s/token**.

Reproduced on `:8020` (`profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`, log `~/ai/logs` or
`/tmp/prof8020b.log` on the Mac; profile delta between two consecutive tables):

| row | calls/step | ms/step |
|---|---:|---:|
| `gemm_nt  N=5120 K=15360 dtype=bf16  #1965 dspark.fc.weight` (dev) | 1 | **1403–2500** |
| `sample_topk  n_vocab=129280  #2105` (host) | 1 | **1125** |
| everything else in the step | | **~23 ms total** |

The same two ops in the fast (:8020 non-reasoning) profile: `dspark.fc` 62 ms (1 call) and not a
top row. The slow path starts when the engine logs
`I MTP coupled verify completed: step N, 3 bound row(s) over request(s) [1], kernel spechub_mtp_trav_verify, domain device`
(the fast 16-token runs never reached it). So a step with the MTP/DSpark coupled verify pays
~2.5 s + 1.1 s in those two ops every step.

## Repro (on the Mac, :8020 with the daily config)

```python
# python3 repro_144.py — python3 - <<'EOF' ...
import json,time,urllib.request
msgs=[{"role":"user","content":("The quick brown fox jumps over the lazy dog. "*17000)}]
for i in range(356): msgs.append({"role":"user" if i%2==0 else "assistant","content":"note %d"%i,"reasoning_content":"thinking about %d"%i})
msgs.append({"role":"user","content":"Say hello in five words."})
tools=[{"type":"function","function":{"name":f"f{i}","description":"d","parameters":{"type":"object","properties":{}}}} for i in range(26)]
body={"model":"DeepSeek-V4.1-Flash","messages":msgs,"tools":tools,"max_tokens":16,"reasoning_effort":"max","stream":True,"stream_options":{"include_usage":True}}
req=urllib.request.Request("http://192.168.1.165:8020/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
t0=time.time(); ts=[]
for line in urllib.request.urlopen(req, timeout=540):
    if line.startswith(b"data: ") and b"[DONE]" not in line:
        d=json.loads(line[6:]); delta=(d.get("choices") or [{}])[0].get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content"): ts.append(time.time()-t0)
print("n=%d gap=%.3fs/tok"%(len(ts),(ts[-1]-ts[0])/(len(ts)-1)) if len(ts)>2 else len(ts))
```
It logs `reason=16` / content in `delta.reasoning_content`. Drop `reasoning_effort` and the
`reasoning_content` fields for the fast control (same prompt shape; `/v1/completions` with a 180k
prompt is also fast, ~23 ms step).

## Do

1. Bench the two ops at the real decode shapes and find why they cost seconds:
   - `gemm_nt` bf16 `N=5120 K=15360` (dspark.fc): a 150 MiB bf16 GEMV at M=1..5 should be well
     under 1 ms. Find the Metal row it hits (libr4d/r4d_ds41_ggml*.metal / .mm; row selection via
     `dspark.fc`/`gemm_nt` dtypes) and why it is 1.4–2.5 s when the coupled verify runs while a
     single call in the fast profile is 62 ms (row count? M? scratch? padded?). Add a row bench
     (tools/bench144.mm or extend an existing bench) + kbench row/fixture as the pattern requires.
   - host `sample_topk` `n_vocab=129280`: ~1.0 s per call is absurd (should be < 1 ms). Look at
     the libref/libavx host implementation and whether it is the `debug-accept-reference-kernels`
     fallback for this op, what `top_k`/temperature the request uses (the request has no
     temperature: defaults), and why it waits (`join us 682`, site `host` timing includes page
     faults). A Metal row for sample_topk or a fast host path — whichever is the smallest correct
     fix; `sample_topk` is on the host-only ops list, the library may only need a faster loop.
2. Fix both (goal: the coupled-verify step goes from ~3.6 s to the ~25–60 ms class), prove with
   the repro: gap ≤ 0.1 s/token on the reasoning request at 172k, and the normal fast arm
   unchanged. Report the before/after profile table (the two rows' ms) and the engine log lines
   (`MTP coupled verify completed …` present).
3. Report `docs/reports/144-dspark-verify-ops.md` in house format with the profile deltas, code
   gates, kbench; task Result + MEMORY.md as usual.

## Constraints

- Mac `:8000` daily is running from `~/ai/src/radiance-mac-daily` (pid 4940 at start) — never kill
  it, do not touch that dir; the shared tree `~/ai/src/radiance-mac` is yours. `:8020` only for
  tests; kill your server after. No other slice holds the Mac. Clean the shared build before the
  gate (`rm -rf ~/ai/src/radiance-mac/build`). Rule: one engine at a time on the Mac for numbers —
  the daily is live: run your `:8020` arms KNOWING the daily contends (profiles are still valid
  for family ranking); if you need quiet numbers say so in the report or ask via the task result.
  (The daily's own request costs 0.3 tok/s while the bug persists — expect contention.)
- Gate: `cd "$PWD" && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD" --json`
  (ccache `__FILE__` trap: `text_test`/`quant_test`/`recipe_test` → rm those 3 `.o`,
  `CCACHE_DISABLE=1 ./build.sh --no-hip -b build-host`, re-gate).
- Commit as `git -c user.name=baKon -c user.email=mike.ski83@gmail.com commit`; push
  `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/144-dspark-verify-ops`.
  Do NOT merge. `touch /home/don/.hermes/cache/scratch/mac_free_144` when done.
- Harness notes: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.

## Result

**Result:** met. `gemm_nt` bf16 `N=5120 K=15360 dspark.fc.weight` was bound at `woff=161780989952`
(~150.7 GiB) into the shared weight arena with `setBuffer:offset:` — a multi-second GPU page-mapping
cliff per launch (`bench144` 4 GiB cold: bind 178.5 ms vs arg 101.1 ms; 150 000 MiB: bind 3343 ms;
hot at offset 0 0.17–0.22 ms). Offsets now ride in the `DsDenseGemm` args (`xoff/woff/yoff`),
every operand binds at 0; `bench144` bind-vs-arg bitdiff 0. Host `sample_topk n_vocab=129280` was
libref's O(k·n_vocab) `topk_next` pool loop (k=1024); replaced with one-pass sorted-set scan
(contract-identical: descending value, ties lower id, NaN skipped, holes -1/-inf), plus the libavx
copy; `bench144` bitdiff 0, 372.78 → 0.93 ms. Profile before → after on the 172k reasoning request:
`dspark.fc` 1855 ms (coupled step; 17 calls cumulative 12 287 ms) → 0.12–0.22 ms decode (cumulative
58.6 ms incl. prefill ~46.6 ms); `sample_topk` 785/797/1267 ms → 1.33/1.37/1.94 ms (cumulative
15 936 → 25.87 ms / 16 calls); profile step sum 3639.8 → 4.0–12.3 ms. Repro: **0.054 s/token**
profiled & unprofiled on the reasoning arm (was 3.3–4.4 s/step), fast arm unchanged **0.047 s/token**
(baseline 0.05); `MTP coupled verify completed: step 30, 3 bound row(s) ... spechub_mtp_trav_verify`
present. kbench rec140 12/12 (5.307e-05), rec141 14/14 (1.952e-04), `kernels.rkb --op sample_topk`
7/7 exact (0.0); full kernels.rkb 824/821 with the same three pre-existing failures. Gate
**`1f45bb46a60862b3` PASS** on code `3c3a7540` (202/202 host, build-mac, smoke-mac
`radiance-on-mac-ok`). Report `docs/reports/144-dspark-verify-ops.md`; fork
`night/144-dspark-verify-ops`; no merge; `:8020` killed, `:8000` already dead.
