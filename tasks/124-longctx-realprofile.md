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
