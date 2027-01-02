# 191 — Mac mainline: merge Radiance v2.14.0 line into 189 `mac/metal` (keep 189 kernels)

**Status:** done — merged `night/118-metal-2140-decode` @ `715e169d` into 189 `mac/metal`
(`bae4c810`) on `night/191-mac-2140-merge`; CMake `VERSION 2.14.0`, 189/184/182/183 Metal
kernels byte-identical and present. Gate **PASS `27e3294a33023f19`** on code tip `7501b72f`
(docs-tip re-gate digest in final answer). Paired quiet `:8021` A/B: 130k **−0.511 %**, 64k
**+0.016 %** vs current 189 base (bars ≤ base +0.5 % MET); 48-token decode within **+0.08…+0.18 %**
(±1 % MET); HE **4/4** both, GSM **8/8** both. Daily `:8000` restored on 189 (`2.13.0`,
`radiance-2.13.0`, `OK`); AMD `:8010` stayed UP; no merge/no daily swap. Pushed fork
`night/191-mac-2140-merge` (ls-remote == HEAD).
**Size:** L · **Date:** 2027-01-01.

## 1. Merge and conflicts

- Merge commit **`f84fb068`** (`Merge branch 'night/118-metal-2140-decode' into
  night/191-mac-2140-merge`) on top of task commit `48513113` / base `bae4c810`.
  Merge base `ad249f94` (RC8/main); source `715e169d` includes `v2.14.0` merge `b83ae04a`, 116
  fixups `4bc8e58c`/`c302bc32`, 117 test fixes `05e94851`, and the 118 `core/engine.cpp`
  comment-terminator fix `13e1c0a8`.
- **Conflict: only `MEMORY.md`** (`CONFLICT (content)` at EOF). Resolved as union: 2.14-line
  slices 116/117/118 lines kept before our 182/183/184/189 lines (chronological order, no
  markers, no line dropped). No marker remains.
- All other shared files auto-merged (`their` 1015 files vs `ours` 18 files; only MEMORY.md
  overlaps). Shared 116 29-file conflict resolutions were already committed in `715e169d`.
- **189 kernel files preserved byte-identically** (`git rev-parse bae4c810:<f>` == index blob):
  `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`, `libr4d/r4d_ds41_ggml_i8.metal`,
  `libr4d/r4d_ds41_ggml_metal.mm`, `deploy/mac/mac-daily.yaml`, `tools/bench182.mm`,
  `tools/bench183.mm`, `tools/bench184.mm`, `tools/bench189.mm`. 2.14's Metal files were
  unchanged by 116 (`git diff` on Metal files = 0) so both sides kept.
- `core/engine.cpp` carries the 118 fix (`Skip publishing if draft CPU-tail lost rows. */` at
  line 2619 closing the block comment; `if (!draft_rows_lost)` finish pass live at 2621).

### Host merge bug found and fixed (`7501b72f`)

`116`'s `core/device/host.cpp` conflict resolution lost the upstream `return RAD_OK;` after the
`#endif` in `h_vmem_swap` (the Apple branch returned early; the non-Apple host path fell off the
end of an `int` function). On the host build this made 3 fast tests abort with
`free(): double free detected in tcache 2` (`engine_base_refill_test`, `device_test`,
`paging_fence_test`, gdb frame in `h_vmem_swap` at `core/device/host.cpp:1068`). Fixed minimally
by restoring `return RAD_OK;` after `#endif` (commit **`7501b72f`**; upstream 2.14 line, both
sides kept). All three tests re-ran green and the full fast suite passed. Honest note: the
`night/118-metal-2140-decode` branch itself still carries this missing return on the Linux host
path (its gates were HIP build-only); parent may want it upstreamed.

## 2. Merge-tree verification (Mac snapshot `~/ai/src/radiance-mac-191`)

- `CMakeLists.txt:4` `project(radiance VERSION 2.14.0 LANGUAGES C CXX)`; `strings
  build/bin/radiance` has `2.14.0`; live candidate server `system_fingerprint` =
  `radiance-2.14.0` (and answered `OK`).
- Binary sha256 `4afdba6518a017ceffe7a3a3b75152abe10486d999d588ef63ae664f4dcc827e`.
- `build/radiance_home/kernels/libr4d.so` sha256
  `732e8d551d23f2dbcd89a7ea20171442977fd86240132f99670afee740ed8ae4` (1830616 B);
  `spechub.so` 88104 B sha256 `27b96c4bb400b749dc1ae5e0bb3eb6c443a0aec130d642fd354d884197648584`.
  Plugin `strings` contain `ds_mhc_mix_wv4` (4 refs), `ds_mhc_mix_wv4_fin`, `ds_mhc_post_collapse_norm_v`,
  `ds_mhc_mix_qf`, `ds_pcn_mix_qfs4`, `ds_index_score_nax_wide`, `ds_index_score_nax_gather_wide`,
  `gg_nax_moe_dev_iq2_q128w2`, and `RADIANCE_MHC_PREFILL` — 189 + 184 + 183 + 182 kernels present.
- Smoke `build/bin/radiance --help` → `radiance-on-mac-ok`; build-mac was a full clean build in
  the new `radiance-mac-191` snapshot (shared `~/ai/src/radiance-mac` untouched).

## 3. Gate (`radiance-mac-191`)

`bun …/harbor/workflow/src/cli.ts gate radiance-mac-191 --repo "$PWD"` on code tip `7501b72f`:

- `build-host`: **220 tests, 100 % passed, 0 failed** (6 skipped: qfn_real_bytes, cputail_mxfp4_layout,
  aql_event, declare_matrix shard0/shard2, dflash_couple_row), 24.1 s (after the first run had
  exposed the three double-free failures above).
- `build-mac`: **passed**, 159.8 s (full build of the new 2.14+189 tree).
- `smoke-mac`: **passed**, `radiance-on-mac-ok` (0.46 s).
- **PASS digest `27e3294a33023f19`**; evidence
  `/home/don/llms/research/harbor/.harbor/evidence/2027-01-02T05-10-49-515Z-radiance-mac-191-27e3294a33023f19.json`.
  Docs-tip re-gate run on the final tip; digest quoted in the slice answer.

## 4. Paired quiet A/B (`:8021`, candidate snapshot vs current 189 base)

Harness: Mac `:8021`; baseline arm `~/ai/src/radiance-mac/build/bin/radiance` with
`~/m191/ab191_base.yaml` (port 8021, `radiance-home` shared 189 home; binary sha
`e559d3ad609d264e05a14b4847f6473c9be3df943306073eb530a64d345a06c2`, version 2.13.0);
candidate arm `~/ai/src/radiance-mac-191/build/bin/radiance` with `~/m191/ab191_cand.yaml`
(port 8021, 191 home; sha `4afdba65…`, version 2.14.0). Both YAMLs = shared 4-slot
`max-num-seqs: 4`, `max-num-batched-tokens: 12288`, same model; `RADIANCE_HOME` set to each
tree's own `build/radiance_home`. Spec ON default, greedy (`temperature: 0`), one fresh boot
per arm, fresh prompts `cache_n=0`, no other Mac engine running, daily `:8000` held down under
the global lease (`daily_window.lease`), both launchd stubs parked
(`~/ai/bin/tf-dash-proxy.py`, `~/ai/tools/tensorfold-1.4.5/tensorfold-1.4.5-macos-arm64/bin/tensorfold-dsv41`);
AMD `:8010` verified 200 before, during and after.

| prompt (tokens) | arm | prompt_ms | tok/s | delta vs base | content_md5 / content |
|---|---:|---:|---:|---:|---|
| 130k (p130150_0, 130 099) | base 189 | 37 830.7 | 3 439.0 | — | `c35d2b67749e460696c2afdfec9d1f40` / "Here are the key" |
| 130k | cand 191 | **37 637.4** | 3 456.6 | **−0.511 %** (≤ +0.5 % MET) | `b4892c858d370a8376d9c5674ed8e573` / "Here are the remaining" |
| 64k (p64150_15000, 64 083) | base 189 | 17 626.9 | 3 635.5 | — | `757acf6a6c24448cfc3037589952e11d` / "Here is a continuation" |
| 64k | cand 191 | **17 629.7** | 3 634.9 | **+0.016 %** (≤ +0.5 % MET) | `757acf6a6c24448cfc3037589952e11d` (same) |

`cache_n=0` both arms both prompts; `predicted_n=4`, `draft_n=9` both. The 130k md5 differs
between arms — same pre-existing spec-ON greedy boot drift recorded in 184/189 (`c35d…` vs
`b489…` both seen as 189 base boots); 64k identical. All three decode rows had identical
content md5s, therefore the 130k drift is the known spec-ON boot variation, not a kernel
regression.

### 48-token decode (3 greedy prompts, `max_tokens: 48`, `temperature: 0`, fresh boot per arm)

| prompt | base tok/s | cand tok/s | delta | tokens | content_md5 |
|---|---:|---:|---:|---:|---|
| code48 | 86.20 | **86.33** | **+0.157 %** | 48 / 48 | `9dd9d19def2c72a3a2b8607365144d17` both |
| prose48 | 48.03 | **48.12** | **+0.176 %** | 48 / 48 | `357615963824f95c7d981d386e09d5d6` both |
| code48b | 85.02 | **85.08** | **+0.077 %** | 48 / 48 | `88319465d05b7dcd7809ef2052c9a272` both |

All within ±1 %; speculation live in both arms (`draft_n` 39/73/41, accepted 34/24/35 each).
Probe scripts on Mac `~/m191/dec_probe.py`; outputs `~/m191/dec191_base.out`, `dec191_cand.out`;
prefill runner `~/m189/run189.py` (same fresh 130k/64k prompts as 189), outputs
`~/m191/ab191_base.out`, `ab191_cand.out`.

### Quality quick check (same arm boots, greedy; Linux `llm_benchmarks` venv)

- HumanEval `--limit 4 --max-tokens 512`: base **4/4**, cand **4/4**; details records 4/4 identical.
- GSM8K `--limit 8 --max-tokens 256`: base **8/8**, cand **8/8**; 7/8 prediction strings identical
  (same pattern as 189's quick check).
- Outputs `/home/don/.hermes/cache/scratch/m191/quality/{base,cand}-{he,gsm}/`.
- A/B outcome: **HOLD/parity plus** — 130k faster by 0.51 %, 64k flat +0.016 %, decode inside
  noise (+0.08…+0.18 %), quality holds. No regression found; version parity 2.14.0 reached.

### Daily hold / restore (quiet window)

- Global lease `mkdir /home/don/.hermes/cache/scratch/daily_window.lease` acquired; guard
  `night-one-up-guard.sh mac-slot` → `OK: AMD :8010 up; Mac window may open`.
- Both launchd stubs parked; daily listener pid 34697 (`radiance --config
  /Users/hlabs1/ai/src/radiance-mac/deploy/mac/mac-daily.yaml`, 2.13.0) killed; both `:8021`
  arms ran one at a time after port/TIME_WAIT clear; base arm pid 42915, cand arm 43198.
- Restore: stubs renamed back; `local.tfdash` respawned the pinned shared build → listener
  **pid 43461** (`radiance --config /Users/hlabs1/ai/src/radiance-mac/deploy/mac/mac-daily.yaml`,
  binary `/Users/hlabs1/ai/src/radiance-mac/build/bin/radiance`), `/health` 200,
  `/v1/models` resident, `Reply with exactly: OK` → **`OK`**, `system_fingerprint`
  **`radiance-2.13.0`** (daily is 189/2.13 as required; no daily swap). Lease released, AMD
  `:8010` 200 throughout. Mistral/shared build untouched.

## 5. Caveats / notes

- The 116-line host.cpp merge bug (missing `return RAD_OK;` in `h_vmem_swap`) is fixed on this
  branch only at `7501b72f`; the 118 branch and the 116 merge commit carry it on Linux host.
- A/B is one boot per arm, one rep per prompt; 130k spec-ON md5 drift is a known pre-existing
  boot variation (same as 184/189), decode content hashes identical. Quick HE/GSM subsets
  (4/8) only, not full 164/200.
- 189/184/182/183 kernel files are byte-identical to the 189 base; 189's row bench and kbench
  floors remain their own evidence (no new row bench or kbench floors were run for this merge
  slice — unchanged kernels, and the task's gate is build-host + build-mac + smoke).
- No merge to `mac/metal`, no daily swap; parent/review handles promotion.
- Push: fork branch `night/191-mac-2140-merge` pushed; `git ls-remote fork refs/heads/night/191-mac-2140-merge`
  == `git rev-parse HEAD`.
