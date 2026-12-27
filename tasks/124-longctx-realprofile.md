# 124 — long-ctx real-world profile: why 22k–270k decode reads 0.1–1.1 tok/s

**Status:** ready
**Size:** M · **Base:** `mac/metal` @ `cafdb79e` · **Branch:** `night/124-longctx-realprofile`
**Deadline: report + push by 21:00 CST.**

## What

Bakon's live traffic on the Mac daily (log `~/ai/logs/radiance-mac.log` on the Mac, build `cafdb79e`, requests after 15:18) is Hermes agents: prompts 17k–272k, 35 tools, up to 4 in flight (`max-num-seqs: 4`), clients abort at 30 s:
- 22 147: cache 0 → abort at 30 s; cache 18432 → TTFT 8.78 s, 19 tok @0.9 tok/s; cache 22128 → TTFT 3.16 s, 30 tok @1.1 tok/s; another at 300 s → 150 tok @0.5 tok/s;
- 30 474: TTFT 97.4 s, 65 tok in 600 s @0.1 tok/s; 112 849: TTFT 213.5 s, 163 tok @0.7 tok/s; 254 839–272 885: 900 s aborts with gen 0 (repeated);
- 444 tok prompt → TTFT 29.84 s (queued behind the rest);
- two `W step: nothing has been logged for 21 s` stall lines.
117's battery said 16.9 tok/s @24k (short ≈44) — live is 10–40× worse. Is that concurrency (`max-num-seqs 4`, 3072-token busy prefill chunks interleaving) or the long-ctx step itself?

## How

1. Read the log for the shapes (grep `done from`, `chat from`); read `docs/reports/117-attn-longctx.md` (indexer fix; attn flat in ctx; long24k battery numbers), `docs/reports/118-prefix-cache.md`.
2. On `:8020` with the current build: single-client TTFT + decode tok/s + tokens/step at ~22k, 30k, 112k prompt (replay the real prompts' lengths; `--log-level`/timings from the request `done` line), then a step op-profile at 22k (the 117/kbench profile harness) to see where the ms go vs the 74 ms short step (attn_sparse_sink? indexer? MoE? mhc?).
3. If the top cost at long ctx has a clear cheap fix (kernel or policy — e.g. prefill chunk, indexer width, draft depth at long ctx), land it gated; else report the data + the recommendation (including whether `max-num-seqs 4` is the real killer).
4. Report `docs/reports/124-longctx-realprofile.md` + Result + MEMORY; gate PASS; push fork `night/124-longctx-realprofile`; **no merge**.

## Acceptance

- Table 22k/30k/112k (single client): TTFT, decode tok/s, tokens/step; step profile at 22k (top ops + ms) vs the short step; a verdict on concurrency vs long-ctx step (quote a 2-concurrent run if cheap);
- fix if clear (with before/after), else recommendation; gate PASS; report + Result.

## Constraints

- **Mac is serialised: wait for `/home/don/.hermes/cache/scratch/mac_free_123` (poll 60 s) before any ssh/build/bench**; 121 → 122 → 123 own the Mac first; do log reading on host first. When done: `touch /home/don/.hermes/cache/scratch/mac_free_124`.
- ssh `-i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`; `:8020` only, kill after; **`:8000` daily is LIVE** (pid 83545) and has real traffic — leave it alone, never kill/restart it; TF parked; AMD `:8010` untouched; `deploy/mac/mac-daily.yaml`: keep `api-key-env` commented.
- Repo root `/home/don/llms/models/research/radiance-mac` (worktree `.worktrees/night/124-longctx-realprofile`).
- Commit as you go. Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/124-longctx-realprofile`; Harbor denies `-f` — delete remote branch then push `-u` if non-ff.
- Gate: `cd <worktree> && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD" --json` (no `--repo` → it defaults to the main checkout).
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.

**Result:** live 0.1–1.1 tok/s is **concurrency, not the single-client long-ctx step**: `:8020` quiet, base build, 96 tok, cache 0 → 22k TTFT 24.16 s / 18.24 tok/s / 2.34 tok/step (step 127.0 ms), 30k 29.22 s / 16.44 / 2.40 (144.5 ms), 112k 200.73 s / 10.23 / 3.77 (357.6 ms); a 22k decoder beside a 112k prefill still reads 3.45 tok/s (step 129 ms, 46 held decode steps), 4×22k per-stream 2.2/4.7/10.7/20.4 tok/s. The daily (pid 83545, 17 154 decode + 272 877 prefill in flight) sat at `engine_steps_held_total 0` under `--prefill-interleave auto` (0.25): decode-step EMA 2.97 s (multi-seq long-ctx) vs ~9 s mixed chunk → `floor(0.25·9/2.97)=0` held steps, decoder advances 1 token per mixed step (request 10 +3 out in 5 mixed steps / 45 s = 0.033 tok/s). The long-ctx *step* is the indexer: 22k decode profile vs 2 337-token short step — `index_topk` 0.02→43.15 ms/8 calls, `index_candidates` 0.47→14.10 ms/1 call, `index_score` 0→0.91; `moe_gemm_ggml` 16.80→16.70, `attn_sparse_sink` 5.69→5.87 flat (indexer = 58 of 79.8 ms device sum; 127−58≈70 = fixed step). 22k chunk step 5.48 s has index_topk 874 ms + candidates 381 + score 275. Fix landed in `libr4d/r4d_ds41_attn.metal`: `ds_index_topk` (C>4096, min(K,C)≤2048) and `ds_index_candidates` (nw≤2048) now 4-byte-pass 256-bin threadgroup-atomic radix threshold select (keys>T + lowest rem positions among key==T via contiguous slices; pin block +inf; selb[2048] list → keep bits; topk score plane no longer -inf-marked, last-reader rule; >2048 / nw>2048 fallbacks unchanged; `#include <metal_atomic>`). Row bench: topk 5.18→0.82 @24.3k, 39.0→0.68 @131k, 81.4→1.29 @275k; cand 15.2→0.32 @24.3k, 87.8→0.54 @131k. Exact vs base kernel: topk diff 0/1024 at 5k–131k, 72 ties/keep cases 0 fail, 30 reps 0; cand 40 cases 0 fail, 30 reps 0; kbench index 10/10 0.000, main 276/275 (pre-existing rec74 mhc_mix hc=8 exact, 1.055e-08), 93b 16/16, 97 4/4. Engine after: 22k TTFT 18.36 s / 32.13 tok/s / 2.26 / 70.4 ms; 30k 22.79 / 31.37 / 2.31 / 72.2; 112k 97.94 / 45.36 / 3.81 / 80.9 (repeat: prefill 18 476/22 755/98 234 ms, step 71.4/70.4/81.1 ms; tok/s moves with draft acceptance — long greedy continuations drift across boots as the 112/117/118 doc drift); 22k beside 112k: 22k 7.08 tok/s (step 71 ms), mixed chunk 6.83→5.00 s, 112k TTFT 255→138 s (prefill 442→820 tok/s), 4×22k 4.4/10.0/25.1/31.3 tok/s. Follow-ups in report: `index_score` (last linear term), auto-interleave `max(1,n)` floor when a decoder waits, and the live log's `ref_ngram_ids` refused `M=6` crash at step 141 (libref; daily restarts also on build-mac libr4d.so relink). Report `docs/reports/124-longctx-realprofile.md`; gates **`c5b461f41e15458d` PASS** on `0b22dcae` (code+report) and **`7822f846169aa462` PASS** on `0a28eb69` (docs tip). Review fix: `ds_index_candidates` one-thread fallback now covers `a->KB > 2048` too (was OOB `selb[2048]` for legal `topk_blocks > 2048`, e.g. C 16 392 block 8 nb 2049 nw 65); `cand_test` gains KB 2049 cases (44 cases 0 failed, bits 1250/1250 & 4098/4098); short-step `index_topk` corrected to 0.20 ms; review-fix tip `b581be7e` gate **`d5d38d45f604385e` PASS**, docs-tip gate **`ea7d9b1a38e307d5` PASS** on `52681d26`, `018d3bdd` gate **`2dec354b0de2f054` PASS** (one flaky host `device_test` fail on the first run of that tip, re-gate green), `777c1332` gate **`ae4e957bb200bb02` PASS**, final report-commit gate **`44f90c8cb1c06424` PASS**; fork `night/124-longctx-realprofile`; no merge.
