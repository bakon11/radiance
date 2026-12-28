# 165c — close the 165b review reject: the missing `persistent` arm + the honesty nits

**Status:** merged · **Size:** S · **Base:** `main` @ `c45b7e29` (rc4 + 167..174 + 165b) · **Branch:** `night/165c-persistent` (tip `51147d48`, review merge, merged `5fee3613`, gate `d51b7285f13488b4`)

## Why (165b review reject, `h165b_review.json`)

165b (merged `c50d6b52`) fixed the bench bindings and the tautological compare, but the review
rejected it:

1. **The `persistent` arm was never re-run.** Acceptance required all seven arms
   (`full,nobar,nopart,fast,precomp,pp,persistent`); `tools/bench165.mm` defines six and the
   corrected table has no persistent row. Its only old number (9.27/9.96 ms) came from the
   broken-kw run. The headline "no bit-exact arm reaches 1.2×" is therefore unchecked.
   **Do:** restore/add the `persistent` arm from `night/165-prefill-attn2` @ `bcd12402` (check what
   it measured: persistent threadgroups?), run it on the corrected inputs, add the row, and let
   the verdict follow — if persistent is bit-exact and ≥ 1.2× then say so.
2. **`kw_nz` literal bar missed** (6,188,653 vs 6,291,456): the zeros are legitimate, but state it
   as a measured comparison against the CPU-model expected count (kw_bad_cpu=0 already loops every
   element) rather than replacing the criterion.
3. **Stale `vs 164` 8.90/9.51 column** still printed by the bench (bench164 has the same binding
   bug) — drop the column or label it stale.
4. **`inputs_ok`** samples only sel[0], pos[M-1], cu[0..1], sink[0] — either hash the whole
   sel/sink/pos arrays before/after, or reword to "sampled".
5. Gate citation: the report must cite the gate PASS on the FINAL tip (165b's report cited the
   code-commit digest `861fe2fd4a2cd45e` for 8c3be077; the tip `0a63f8f4` had
   `89ab1303c2f5571a`; state both plainly, no drift).

## Bar / acceptance

- All seven arms re-run on the Mac, corrected table (incl. persistent), bitdiff real per arm.
- Report `docs/reports/165-prefill-attn2.md` updated; Result in task; one MEMORY line appended
  (never rewrite); gate PASS on final tip; push fork `night/165c-persistent` (own call, askpass,
  no -f). **No merge.** Hard stop 35 min. Bench-only: no engine, do not touch `:8000`/`:8020`/`:8010`.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Bench binary runs directly on the Mac
  GPU: `~/m165b/` (165b run), `~/m165c/` new. **Daily `:8000` is UP idle — expected (165b ran the
  same way), do not stop/start it; `:8020` must be free** (165b is done). No other bench should be
  running (check `ps aux | grep -E 'radiance|bench'`; stray spinning benches: kill by PID).
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- `fork` = GitHub; verify `ls-remote fork refs/heads/night/165c-persistent` == `rev-parse HEAD`.

## Result (NO-CHANGE stands; bench-only)

**All seven arms re-run on corrected inputs; `persistent` restored and bit-exact, but not ≥ 1.2×.**
`tools/bench165.mm`: added `persistent` arm (source substitution from 165's candidate
`~/m165/cand1.metal`: QK left operands + QK/PV destination cooperative tensors held live across
blocks, replacing `acc[4][2]`); `kw_nz` now compared against the CPU-model expected nonzero byte
count (printed `kw_nz=<measured> (cpu_model=<expected>)`, no literal 6,291,456 bar); dropped the
stale hard-coded `vs 164` column; replaced sampled inputs with whole-array FNV-1a hashes of
`sel`/`pos`/`cu`/`sink` before/after. Re-run M=6144 (`~/m165c/bench165.out`): full 7.63/8.11 ms
(bitdiff 0); nobar 7.37/7.07 = 1.035×/1.147× (48,731,022/54,843,978 racy diffs); nopart
7.07/7.54 = 1.079×/1.076× (16,214,887/17,419,484 diffs, matches review); fast 7.57/8.06 =
1.008×/1.006× (0); precomp 8.07/7.67 = 0.945×/1.057× (0); pp 8.84/9.22 = 0.863×/0.880× (0);
**persistent 7.94/8.45 = 0.961×/0.960× (0 diffs)** — bit-exact, slower both ratios; old
9.27/9.96 was the broken-kw run. Checks: ratio1 `kw_nz=6,188,653 (cpu_model=6,188,653)`,
ratio2 `kw_nz=3,094,503 (cpu_model=3,094,503)`, `kw_bad_cpu=0`, whole-array input hashes equal
(`ok=1`) both ratios; M=256 sanity `kw_nz=257,949/128,920 (cpu_model same)`, `ok=1`. No
bit-exact arm reaches 1.2×; **NO-CHANGE stands**, no engine/MSL change. Report
`docs/reports/165-prefill-attn2.md`; artifacts `~/m165c/`; engine untouched (`:8000` left up,
`:8020`/`:8010` never touched); gate **e24d142dca22d9ac PASS** on `326cb7a3` (ccache `__FILE__` trap
`text/quant/recipe` `.o` rebuilt with `CCACHE_DISABLE=1`; build-mac 144.4 s, smoke-mac ok), docs
follow-up re-gated **9fef90e5be6ca0ed PASS** on `89b54218` (the final tip); fork `night/165c-persistent` pushed; no merge.
