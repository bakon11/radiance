# 176 — fix the `adv_row` segfault (daily crashes during BB quick)

**Status:** fixed · **Base:** `main` @ `64176cfb` · **Branch:** `night/176-adv-crash`

## Stack (production and reproduced)

All sightings, `.ips` frames at `/Library/Logs/DiagnosticReports/radiance-2026-12-28-*.ips`:

```
EXC_BAD_ACCESS / SIGSEGV KERN_INVALID_ADDRESS at 0xfffffe95d0730f6c / 0xffffffdfb7f9b700 / ...
  rad::adv_row(rad::AdvanceArgs const&, int)          core/sched/advance_impl.h:130
  rad::step_advance(rad::AdvanceArgs const&, void*)   core/sched/advance.cpp
  rad::Engine::advance_all(int, int, bool, int)       core/engine_draft.cpp
  rad::Engine::issue_block_drafter(int, ...)  (13:05, 13:34) / rad::Engine::issue_ahead(...)  (04:23, 12:33)
  rad::Engine::step_loop()
```

Symbolized against `build/bin/radiance` (adw_row at `0x100127634`; both crash PCs in the
current binary): `adv_row+476` (`0x100127810`, `ldr w3,[x26]`, `ADV_BLOCK` path in
`issue_block_drafter`) and `adv_row+1536` (`0x100127c34`, `ldr w22,[x26]`, `ADV_TRUNK` path in
`issue_ahead`) are both the first read of `StepSlot::ctx` through
`x26 = &a.st[sid[i]]` (`smaddl x26, w11, 844, st`). In every crash the registers show
`sid[i]` garbage (e.g. `-1848567783`, `195491802`, `-1375634942`), and `cu[i]`/`q[i]`/`rows[i]`
garbage too — the whole staged row in the slab was uninitialised/foreign bytes, not a bad slot
index alone.

## Cause

`m_memcpy_ranges_async` (`core/device/metal.cpp`) computed **one** `extent` for both sides of the
copy: `extent = max(prefix, max_i(range[i].src + bytes), max_i(range[i].dst + bytes))`.
`RadCopyRange`s are block-table restages: their **dst** offsets point into the slab's block-table
region (`bt_base + table offset`, up to the whole ~25 MiB table region — e.g. `extent=7,061,252`
B for a 2-range decode build), while their **src** offsets are payload words in the small staged
span (`~500 KiB`). On Metal the upload is a blit when `span_of(src, extent)` and
`span_of(dst, extent)` both succeed.

The staging ring (`ring_.bytes = 428,308,352`, increment `need ≈ 535 KB`) keeps one span per
build; when `off` is within `extent` of the ring end (e.g. crash build
`off=421,990,912`, `need=535,040`, `extent=7,061,252` → `off+extent=429,052,164 > 428,308,352`),
`span_of(src, extent)` fails even though the source payload (`sext ≈ 501 KB`) fits perfectly.
`span_of` then runs its `gpuAddress` fallback loop over every registered MTLBuffer; on boots
where a huge buffer's `gpuAddress` range numerically covers the ring's host pointer, the host
pointer is misidentified as a device pointer into that buffer, returning
`sspan=1, so=46,515,851,776` instead of the ring offset `421,990,912` (with `dspan=1`). The
blit then copies 500,736 bytes of weights/unrelated memory from the wrong buffer/offset into the
slab prefix, overwriting `cu`/`sid`/`q`/`rows`/`ctx` with garbage; the immediate
`advance_all(ADV_BLOCK)`/`ADV_TRUNK` reads `sid[0]` garbage and faults in `adv_row`. On boots
whose ring host pointer does not collide with a `gpuAddress` range, `sspan` is false and the
correct fallback `memcpy` runs — hence the rare, boot-dependent sightings. The `sspan` failure
starts only in the last `extent` bytes of every ring cycle (~10 steps before wrap), which is
also why the crash appears mid/late request after hundreds of builds.

Instrumented evidence on the crashing build (`RADIANCE_ADV_DBG`, `~/m176/dbg_crash.log`):

```
COPY dst=0x124174000 src=0x10ad5179200 prefix=500736 n=2 extent=7061252 sspan=1 so=46515851776 dspan=1 dof=0 aligned=1
BUILD step=280 pass=1 n_seq=1 n_tok=5 off=421990912 need=535040 used=500992 ring=428308352 bt_base=500736 h_sid0=0 h_cu0=0 h_q0=5 h_rows0=1 h_ctx0=281
ADV mode=6 n=1 i=0 slab=0x124174000 sid=-90451936 cu=2075633768 q=-1449654957 ctx=229169422 rows=...
```

The `BUILD` staged row 0 valid; the next `ADV` read the slab immediately after the wrong blit.

## Fix

- `core/device/metal.cpp` `m_memcpy_ranges_async`: compute separate `sext` (prefix + source
  ranges only) and `dext` (prefix + destination ranges only), and call `span_of(src, sext)` /
  `span_of(dst, dext)`. The source extent now stays inside the reserved stage
  (`sext ≤ used` by construction), so the source span is always found and the blit path is
  taken with the correct buffer/offset; this mirrors `m_memcpy_2d_async`, which already uses
  separate source/destination extents. (The same shared-extent bug was only in ranges; single
  copies/2-d use one extent for equal-sized sides.)
- Bounds guard: added `AdvanceArgs::n_slot` (set from `cfg_.max_seqs` in
  `Engine::advance_all` and `Engine::tree_compact`); `adv_row` and `adv_compact` skip a row
  whose `sid` is outside `[0, n_slot)` instead of dereferencing `a.st[slot]`. `n_slot = 0`
  keeps host tests/reference callers unchecked.
- Kernel twin `core/sched/advance.hip` shares `adv_row`/`AdvanceArgs`, so it gets the same
  guard; the defect itself was the Metal host staging copy, not advance logic.
- Host test: `a_corrupt_rows_slot_index_is_skipped_not_dereferenced` in
  `tests/advance_test.cpp` (out-of-range sid skipped, in-range row advances; `n_slot=0`
  unchecked convention preserved).

## Verification

**Repro before** (base `64176cfb` binary, BB-quick-style two-request chat: warmup + one 200-token
`chat` stream, `--passes 1 --warmup 1 --decode --categories chat`, probe then sequence):
- Production: 3 `.ips` (`04:23:25` pid 59797, `12:33:44` pid 91687, `13:05:10` pid 17095).
- Controlled goal: 3/9 two-request sequences crashed (`13:34:08`, `13:34:33` `.ips` + 1/5 in the
  instrumented build, same `adv_row` stack); one further 4-request trial crashed the same way.

**Repro after** (fixed binary, 3 fresh boots × 4 sequential two-request sequences = 12 sequences
/ 24 requests on `:8020`): **12/12 sequences ok, 0 crashes**, server alive after every boot,
`.ips` count unchanged (7 → 7). Each sequence runs the same `chat` corpus 200-token requests;
the `:8020` build covers ~10 ring wraps across the 3 boots. `vb_*.json` all `ok=true`;
`fixed_boot{1,2,3}.log` have 8 `done` lines each, no segfault.

**No new drift:** doc probe (`~/doc_prompt.txt`, 2346 tok, greedy 120, `run170.py`, 3 fresh
reps): all three md5 **`53010bc8`** (matches the base/fold md5 `53010bc8` recorded for this exact
probe/salt in slice 175b). Smoke (`smoke176.py`): 4 docs bit-identical to base
(`~/m175b/smoke_out.json`: 18f38bc0 / 74a5799c / fb6f140f / ba3ab188), image `Red`, caps
chat/tools/reasoning/grammar/image/logprobs true. No MSL/kernel touched → no fixture/floor
re-check needed.

**Honest status:** the fix is proven against the reproducible crash: the exact corrupting blit
(`sspan=1, so=46,515,851,776` from a host pointer near the ring end) was observed in the
instrumented binary, and the invariant after the fix (`sext ≤ used`, so the source span always
succeeds) removes its trigger. After: 12/12 sequences / 24 requests, 3 boots, 0 crashes vs 3/9
base sequences + 3 production `.ips`. It is not a claim about every possible allocation layout,
but the wrong-buffer fallback can no longer be entered from this path.

## Artifacts / harness

Mac `~/m176/`: `cfg8020.yaml`, `radiance-2026-12-28-*.ips` (+ `new/` 13:34 pair),
`base_serve.log`/`fresh*.log`/`fixed_boot*.log`, `dbg_crash.log`, `trial*.log`,
`doc_out/` (`fixed_doc_r{1,2,3}.json`), `smoke176.py`, `smoke176_out.json`, `run170.py`,
`arms_doc.json`. Host scratch `/home/don/.hermes/cache/scratch/m176/` holds the same logs,
`vb_*.json`, `repro_min.py`, `trial*.sh`, `gate*.log`.
Build: `scripts/mac/mac-build.sh` from this worktree. `:8020` killed; daily `:8000` stopped and
left **down**; `:8010` untouched.
Gate: PASS `d1a0e4604e9131cf` on `0ceab35e`.
