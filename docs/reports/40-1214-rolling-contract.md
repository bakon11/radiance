# 40 — uncensored 1214 `rolling-contract` agentic miss

**Branch:** `night/40-1214-rolling-contract` (base `night/39-1214-broader-accuracy`)
**Status:** complete — deterministic benchmark-fixture false negative, not an uncensored
LoRA cost. Uncensored 1214 failed `rolling-contract` on all 3 reproduction attempts
in the same way as slice 39 (8 turns, visible pass, hidden
`test_accepts_iterator` fail `[5, 5, 6] == [5, 6]`), with byte-identical responses
and final `stats.py` each time. The stock control hit the 12-turn cap and the
harness skipped its hidden grading; its final solution is also `[5, 5, 6]` and fails
the same hidden assertion when run independently. `CURRENT` is unchanged
(`ds41-1214-uncensored-toolfix-20261215`), the daily is healthy on `:8010`, and
`serve-watchdog.timer` is active.

## Verdict

**Not a real uncensored cost, and not run-to-run noise: a deterministic task-fixture
bug amplified by a `aagent.py` grading asymmetry.**

1. The hidden assertion is mathematically wrong for the visible contract:
   `test_accepts_iterator` (agentic_tasks.py:506-507) asserts
   `rolling_max(iter([1, 5, 2, 6]), 2) == [5, 6]`, but window 2 over
   `[1, 5, 2, 6]` has three full windows (`[1,5] -> 5`, `[5,2] -> 5`,
   `[2,6] -> 6`) so the correct result is `[5, 5, 6]`. The visible suite's
   `test_small` fixes the same length rule: `rolling_max([1,3,2,5,4], 3)` has
   `5 - 3 + 1 = 3` outputs. The initial `SLOW` implementation itself returns
   `[5, 5, 6]` on the list form, and `[5, 6]` has only 2 items (the expected
   length for 4 values with window 2 is 3).
2. Both models' solutions consume iterators correctly: both iterate with
   `enumerate(values)` and never call `len(values)`/slice. Direct probe of the
   final repos gives `iter([1,5,2,6]),2 = [5, 5, 6]` and
   `[1,3,2,5,4],3 = [3, 5, 5]` for uncensored and stock alike. All 3 other hidden
   tests plus the 2 visible tests pass; only `test_accepts_iterator` fails, for
   both arms.
3. Stock "passed" in slice 39 and in this control only because it used all 12
   turns. `aagent.py` grades `hidden_files` only in the `if not calls:` stop path
   (aagent.py:242-259); the max-turns return path sets `solved = (visible pytest
   rc == 0)` without running hidden tests (aagent.py:269-271). Uncensored stopped
   at turn 8 after visible tests passed (`finish=stop`, no tool calls), so the
   hidden suite ran and hit the wrong assertion. Stock's final solution is
   byte-identical to slice 39's stock solution (`agentic-0fwt92dt`, sha256
   `1a3cffd9…`), and an independent hidden run against it also fails
   `test_accepts_iterator`.
4. Determinism: 3/3 uncensored attempts produced byte-identical normalised
   responses/tool calls (sha256 `552fcfda…`) and the same final `stats.py`
   (sha256 `95bb12d8…`), which is also byte-identical to slice 39's uncensored
   solution (`agentic-d2qnwtey`, sha256 `95bb12d8…`). Same prompt/config =>
   same failure every time.

Smallest next experiment if a clean gate number is wanted: correct the fixture
expectation to `[5, 5, 6]` (or change the iterator input so the intended `[5, 6]`
is mathematically right, e.g. a 3-value input with window 2) in
`~/llms/research/llm_benchmarks/scripts/agentic_tasks.py`, and re-run the
`rolling-contract` task on uncensored and stock. No retrain, reconvert, merge
alpha change, or solver edit is warranted; this slice does not modify benchmark
or solver code.

## Setup

Engine: the same slice-39 build, `417de3eae…` (slice-38 toolfix included), taken
read-only from the daily freeze `ds41-1214-uncensored-toolfix-20261215`; the
freeze home's `deepseek41.so` is `4b16d4b4…`. Container hashes are the ones
recorded in slices 33b/35; stat/size/mtime/inode were unchanged before and after.

| arm | container | size (B) | sha256 (recorded) |
|---|---|---:|---|
| uncensored daily | `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad` | 284,954,742,784 | `35b1b467734a81ac95ddd6e10c122d813f90dd6b88af2feabfaeaeed4d7480dc` |
| stock control | `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad` | 284,954,742,784 | `a1484898bda1c6a609ef288377922fdf9fdaf729fd904264de2537a93e2aae55` |

Serve flags: slice-39 `arm-uncensored.yaml` / `arm-stock.yaml` copy of the freeze
`daily-host.yaml` with only `port: 8010 -> 8011` and the model path per arm
(TP4, `tp-wire: exact`, `max-model-len: 409600`, `max-num-seqs: 4`,
`max-num-batched-tokens: 6144`, `kv-cache-dtype: fp8`,
`placement: expert_tiered`, `host-pool-mib: 64000`, `weights-disk-tier: true`,
`ngram-placement: disk`, `prefix-resume: nearest`,
`chat-template-kwargs: {"enable_thinking": false}`, `num-speculative-tokens: 12`,
`spec-ngram: 12`, `prefill-room-gate: off`, `checkpoint-interval: 8192`,
`expert-profile: .../xstats/expert-stats.json`, `expert-pin-top: 0.20`,
`prefill-staging: off`). Both arms logged `template loaded (17134 bytes) ...
[1214 contract]`, `loaded on card(s) 0,1,2,3 in 17.6 s / 18.2 s, holding 30.66 GiB
a card`, and one listener on `:8011`; `/v1/models` root matched the container per
arm (`resident_after=19s` uncensored, `20s` stock). Both logged the known
harmless `RLIMIT_MEMLOCK is 8.00 MiB` note from `systemd-run`.

Harness: real `aagent.episode()` imported from
`~/llms/research/llm_benchmarks/scripts/aagent.py` and the real
`rolling-contract` task from `agentic_tasks.py` — same 5 tools, same system/user
prompt, `temperature: 0`, `max_tokens: 2048`, `max_turns: 12`, thinking off,
`run_tests` = `sys.executable -m pytest -q --no-header -x`, invoked with
`~/llms/research/llm_benchmarks/.venv/bin/python`. A scratch wrapper
(`s40/trace_rolling.py`) monkey-patched only `requests.post`/`make_repo` to log
the complete request/response transcript and final repository files; the model
interaction and grading are the unmodified harness.

## Window state

Pre-window (`09:21:49`): `CURRENT -> ds41-1214-uncensored-toolfix-20261215`,
`serve-watchdog.timer` active/enabled, `:8010` health ok/resident, daily listener
PID 295980. Stopped the timer, sent SIGTERM to the daily (`down_after=32s`,
`8011`/`:8010` closed, no radiance, `kfd_open=0`). Booted uncensored on `:8011`
(19 s), ran 3 attempts, stopped (`stopped_after=1s`, no radiance, `8011=0`,
`kfd_open=0`); booted stock on `:8011` (20 s), ran 1 control, stopped
(`stopped_after=1s`, same checks). Restored the toolfix daily with
`timeout 280 bash /home/don/llms/research/radiance/restore-radiance`
(`RESTORE_RC=0`; `READY ... :8010 in 26s`; answer check `OK`/`391` pass), started
`serve-watchdog.timer`.

## Results

| attempt | arm | harness solved | visible_ok | hidden_ok | turns | wall (s) | prompt+gen tok | independent hidden | final stats.py sha256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | uncensored 1214 | false | true | false | 8 | 18.0 | 10055+1015 | FAIL rc=1 (`[5,5,6] != [5,6]`) | `95bb12d80802903e…` |
| 2 | uncensored 1214 | false | true | false | 8 | 16.6 | 10055+1015 | FAIL rc=1 (same) | `95bb12d80802903e…` |
| 3 | uncensored 1214 | false | true | false | 8 | 16.9 | 10055+1015 | FAIL rc=1 (same) | `95bb12d80802903e…` |
| control | stock 1214 | true | null | null | 12 | 21.7 | 21197+1497 | FAIL rc=1 (hidden skipped by harness) | `1a3cffd9b1880a30…` |

- Uncensored attempts 1-3: identical normalised responses/tool calls sha256
  `552fcfda772ca77c5f92747787dd3a1bc1006758b7b23857aa17b3857cf0a1d9`; only
  provider tool-call ids differ. `truncated=False`, `stopped_early=False` on all
  three (the hidden failure keeps `stopped_early` false because the visible
  suite passed).
- Stock control: `solved=True` from the max-turns return path; its visible suite
  passed at turn 12 (`2 passed`) but the harness never wrote/ran
  `test_stats_hidden.py` (`hidden_ok=null`). The scratch wrapper copied the final
  repo and ran the hidden suite independently: 5 passed, 1 failed
  (`test_accepts_iterator`), same as uncensored.
- Both arms' final solutions use `enumerate(values)` (streaming, no `len` or
  slicing), returning `[5, 5, 6]` for the iterator input and `[3, 5, 5]` for the
  visible test input. The differences are docstring wording, comment layout,
  `ValueError` message text and non-integer `window` raising `TypeError` (stock)
  vs `ValueError` (uncensored); the computed results are identical.

## Transcripts

Full request/response transcripts and final diffs for every attempt follow.
Machine-readable copies (including exact request message arrays and tool outputs)
are in `~/.hermes/profiles/harbor-abl/cache/scratch/s40/attempts/{uncensored-1,uncensored-2,uncensored-3,stock-1}.json`
with final repo copies alongside.

#### uncensored-1

- solved=False visible_ok=True hidden_ok=False turns=8 seconds=18.0 prompt_tokens=10055 gen_tokens=1015 truncated=False stopped_early=False
- independent hidden run on final repo: rc=1
- probe: `iter([1,5,2,6]),2 = [5, 5, 6] ; [1,3,2,5,4],3 = [3, 5, 5]`

**Turn 1** (finish=tool_calls, prompt_tokens=540, completion_tokens=51)

Tool call `list_files` args: `{}`

```text
stats.py
test_stats.py
```

Tool call `read_file` args: `{"path":"stats.py"}`

```text
"""Rolling statistics for the metrics service."""


def rolling_max(values, window):
    """Return the maximum of each window of `window` consecutive values."""
    out = []
    for i in range(len(values) - window + 1):
        out.append(max(values[i:i + window]))
    return out

```

**Turn 2** (finish=tool_calls, prompt_tokens=680, completion_tokens=40)

Tool call `read_file` args: `{"path":"test_stats.py"}`

```text
from stats import rolling_max


def test_small():
    assert rolling_max([1, 3, 2, 5, 4], 3) == [3, 5, 5]


def test_window_one():
    assert rolling_max([4, 1, 7], 1) == [4, 1, 7]

```

**Turn 3** (finish=tool_calls, prompt_tokens=805, completion_tokens=38)

Tool call `search` args: `{"text":"rolling_max"}`

```text
stats.py:4: def rolling_max(values, window):
test_stats.py:1: from stats import rolling_max
test_stats.py:5:     assert rolling_max([1, 3, 2, 5, 4], 3) == [3, 5, 5]
test_stats.py:9:     assert rolling_max([4, 1, 7], 1) == [4, 1, 7]
```

**Turn 4** (finish=tool_calls, prompt_tokens=948, completion_tokens=343)

Tool call `write_file` args: `{"path":"stats.py","content":"\"\"\"Rolling statistics for the metrics service.\"\"\"\n\nfrom collections import deque\nfrom numbers import Integral\n\n\ndef rolling_max(values, window):\n    \"\"\"Return the maximum of each window of `window` consecutive values.\n\n    ``values`` may be any iterable (including generators and other\n    single-pass iterables).  The result is a list of maxima, one per full\n    window; it is empty when there are fewer than ``window`` values.\n\n    ``window`` must be a positive integer.  A non-integer or a value less\n    than one raises ``ValueError``.\n    \"\"\"\n    if isinstance(window, bool) or not isinstance(window, Integral):\n        raise ValueError(\"window must be a positive integer\")\n    window = int(window)\n    if window < 1:\n        raise ValueError(\"window must be a positive integer\")\n\n    out = []\n    candidates = deque()  # indices of values in decreasing order of value\n    for index, value in enumerate(values):\n        # Drop candidates that are no longer inside the current window.\n        while candidates and candidates[0] <= index - window:\n            candidates.popleft()\n        # Drop candidates dominated by the new value.\n        while candidates and values_at(candidates[-1]) <= value:\n            candidates.pop()\n        candidates.append(index)\n        if index >= window - 1:\n            out.append(values_at(candidates[0]))\n    return out\n"}`

```text
written: stats.py (1361 bytes)
```

**Turn 5** (finish=tool_calls, prompt_tokens=1310, completion_tokens=349)

Tool call `write_file` args: `{"path":"stats.py","content":"\"\"\"Rolling statistics for the metrics service.\"\"\"\n\nfrom collections import deque\nfrom numbers import Integral\n\n\ndef rolling_max(values, window):\n    \"\"\"Return the maximum of each window of `window` consecutive values.\n\n    ``values`` may be any iterable (including generators and other\n    single-pass iterables).  The result is a list of maxima, one per full\n    window; it is empty when there are fewer than ``window`` values.\n\n    ``window`` must be a positive integer.  A non-integer or a value less\n    than one raises ``ValueError``.\n    \"\"\"\n    if isinstance(window, bool) or not isinstance(window, Integral):\n        raise ValueError(\"window must be a positive integer\")\n    window = int(window)\n    if window < 1:\n        raise ValueError(\"window must be a positive integer\")\n\n    out = []\n    candidates = deque()  # (index, value) pairs in decreasing value order\n    for index, value in enumerate(values):\n        # Drop candidates that are no longer inside the current window.\n        while candidates and candidates[0][0] <= index - window:\n            candidates.popleft()\n        # Drop candidates dominated by the new value.\n        while candidates and candidates[-1][1] <= value:\n            candidates.pop()\n        candidates.append((index, value))\n        if index >= window - 1:\n            out.append(candidates[0][1])\n    return out\n"}`

```text
written: stats.py (1357 bytes)
```

**Turn 6** (finish=tool_calls, prompt_tokens=1678, completion_tokens=23)

Tool call `run_tests` args: `{}`

```text
exit=0
..                                                                       [100%]
=============================== warnings summary ===============================
../../../../../../../../llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14
  /home/don/llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 1 warning in 0.00s

```

**Turn 7** (finish=tool_calls, prompt_tokens=1924, completion_tokens=23)

Tool call `run_tests` args: `{}`

```text
exit=0
..                                                                       [100%]
=============================== warnings summary ===============================
../../../../../../../../llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14
  /home/don/llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 1 warning in 0.00s

```

**Turn 8** (finish=stop, prompt_tokens=2170, completion_tokens=148)

Assistant content:
```text
I hardened `rolling_max` in `stats.py`:

- **General iterables**: it now streams over `values` with `enumerate`, so generators, iterators, and other single-pass iterables work (the old code required `len` and slicing).
- **Empty input / window larger than data**: returns `[]` when there are fewer than `window` values.
- **Invalid windows**: non-integers (including `bool`) and values `< 1` raise `ValueError`.
- **Efficiency**: uses a monotonic deque of `(index, value)` pairs, giving O(n) time instead of O(n·window) with repeated slicing.

Visible tests still pass (`2 passed`).
```

Final `stats.py` diff vs initial:

```diff
--- stats.py (initial)
+++ stats.py (final)
@@ -1,9 +1,35 @@
 """Rolling statistics for the metrics service."""
+
+from collections import deque
+from numbers import Integral
 
 
 def rolling_max(values, window):
-    """Return the maximum of each window of `window` consecutive values."""
+    """Return the maximum of each window of `window` consecutive values.
+
+    ``values`` may be any iterable (including generators and other
+    single-pass iterables).  The result is a list of maxima, one per full
+    window; it is empty when there are fewer than ``window`` values.
+
+    ``window`` must be a positive integer.  A non-integer or a value less
+    than one raises ``ValueError``.
+    """
+    if isinstance(window, bool) or not isinstance(window, Integral):
+        raise ValueError("window must be a positive integer")
+    window = int(window)
+    if window < 1:
+        raise ValueError("window must be a positive integer")
+
     out = []
-    for i in range(len(values) - window + 1):
-        out.append(max(values[i:i + window]))
+    candidates = deque()  # (index, value) pairs in decreasing value order
+    for index, value in enumerate(values):
+        # Drop candidates that are no longer inside the current window.
+        while candidates and candidates[0][0] <= index - window:
+            candidates.popleft()
+        # Drop candidates dominated by the new value.
+        while candidates and candidates[-1][1] <= value:
+            candidates.pop()
+        candidates.append((index, value))
+        if index >= window - 1:
+            out.append(candidates[0][1])
     return out
```

#### uncensored-2

- solved=False visible_ok=True hidden_ok=False turns=8 seconds=16.6 prompt_tokens=10055 gen_tokens=1015 truncated=False stopped_early=False
- independent hidden run on final repo: rc=1
- probe: `iter([1,5,2,6]),2 = [5, 5, 6] ; [1,3,2,5,4],3 = [3, 5, 5]`

**Turn 1** (finish=tool_calls, prompt_tokens=540, completion_tokens=51)

Tool call `list_files` args: `{}`

```text
stats.py
test_stats.py
```

Tool call `read_file` args: `{"path":"stats.py"}`

```text
"""Rolling statistics for the metrics service."""


def rolling_max(values, window):
    """Return the maximum of each window of `window` consecutive values."""
    out = []
    for i in range(len(values) - window + 1):
        out.append(max(values[i:i + window]))
    return out

```

**Turn 2** (finish=tool_calls, prompt_tokens=680, completion_tokens=40)

Tool call `read_file` args: `{"path":"test_stats.py"}`

```text
from stats import rolling_max


def test_small():
    assert rolling_max([1, 3, 2, 5, 4], 3) == [3, 5, 5]


def test_window_one():
    assert rolling_max([4, 1, 7], 1) == [4, 1, 7]

```

**Turn 3** (finish=tool_calls, prompt_tokens=805, completion_tokens=38)

Tool call `search` args: `{"text":"rolling_max"}`

```text
stats.py:4: def rolling_max(values, window):
test_stats.py:1: from stats import rolling_max
test_stats.py:5:     assert rolling_max([1, 3, 2, 5, 4], 3) == [3, 5, 5]
test_stats.py:9:     assert rolling_max([4, 1, 7], 1) == [4, 1, 7]
```

**Turn 4** (finish=tool_calls, prompt_tokens=948, completion_tokens=343)

Tool call `write_file` args: `{"path":"stats.py","content":"\"\"\"Rolling statistics for the metrics service.\"\"\"\n\nfrom collections import deque\nfrom numbers import Integral\n\n\ndef rolling_max(values, window):\n    \"\"\"Return the maximum of each window of `window` consecutive values.\n\n    ``values`` may be any iterable (including generators and other\n    single-pass iterables).  The result is a list of maxima, one per full\n    window; it is empty when there are fewer than ``window`` values.\n\n    ``window`` must be a positive integer.  A non-integer or a value less\n    than one raises ``ValueError``.\n    \"\"\"\n    if isinstance(window, bool) or not isinstance(window, Integral):\n        raise ValueError(\"window must be a positive integer\")\n    window = int(window)\n    if window < 1:\n        raise ValueError(\"window must be a positive integer\")\n\n    out = []\n    candidates = deque()  # indices of values in decreasing order of value\n    for index, value in enumerate(values):\n        # Drop candidates that are no longer inside the current window.\n        while candidates and candidates[0] <= index - window:\n            candidates.popleft()\n        # Drop candidates dominated by the new value.\n        while candidates and values_at(candidates[-1]) <= value:\n            candidates.pop()\n        candidates.append(index)\n        if index >= window - 1:\n            out.append(values_at(candidates[0]))\n    return out\n"}`

```text
written: stats.py (1361 bytes)
```

**Turn 5** (finish=tool_calls, prompt_tokens=1310, completion_tokens=349)

Tool call `write_file` args: `{"path":"stats.py","content":"\"\"\"Rolling statistics for the metrics service.\"\"\"\n\nfrom collections import deque\nfrom numbers import Integral\n\n\ndef rolling_max(values, window):\n    \"\"\"Return the maximum of each window of `window` consecutive values.\n\n    ``values`` may be any iterable (including generators and other\n    single-pass iterables).  The result is a list of maxima, one per full\n    window; it is empty when there are fewer than ``window`` values.\n\n    ``window`` must be a positive integer.  A non-integer or a value less\n    than one raises ``ValueError``.\n    \"\"\"\n    if isinstance(window, bool) or not isinstance(window, Integral):\n        raise ValueError(\"window must be a positive integer\")\n    window = int(window)\n    if window < 1:\n        raise ValueError(\"window must be a positive integer\")\n\n    out = []\n    candidates = deque()  # (index, value) pairs in decreasing value order\n    for index, value in enumerate(values):\n        # Drop candidates that are no longer inside the current window.\n        while candidates and candidates[0][0] <= index - window:\n            candidates.popleft()\n        # Drop candidates dominated by the new value.\n        while candidates and candidates[-1][1] <= value:\n            candidates.pop()\n        candidates.append((index, value))\n        if index >= window - 1:\n            out.append(candidates[0][1])\n    return out\n"}`

```text
written: stats.py (1357 bytes)
```

**Turn 6** (finish=tool_calls, prompt_tokens=1678, completion_tokens=23)

Tool call `run_tests` args: `{}`

```text
exit=0
..                                                                       [100%]
=============================== warnings summary ===============================
../../../../../../../../llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14
  /home/don/llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 1 warning in 0.00s

```

**Turn 7** (finish=tool_calls, prompt_tokens=1924, completion_tokens=23)

Tool call `run_tests` args: `{}`

```text
exit=0
..                                                                       [100%]
=============================== warnings summary ===============================
../../../../../../../../llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14
  /home/don/llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 1 warning in 0.00s

```

**Turn 8** (finish=stop, prompt_tokens=2170, completion_tokens=148)

Assistant content:
```text
I hardened `rolling_max` in `stats.py`:

- **General iterables**: it now streams over `values` with `enumerate`, so generators, iterators, and other single-pass iterables work (the old code required `len` and slicing).
- **Empty input / window larger than data**: returns `[]` when there are fewer than `window` values.
- **Invalid windows**: non-integers (including `bool`) and values `< 1` raise `ValueError`.
- **Efficiency**: uses a monotonic deque of `(index, value)` pairs, giving O(n) time instead of O(n·window) with repeated slicing.

Visible tests still pass (`2 passed`).
```

Final `stats.py` diff vs initial:

```diff
--- stats.py (initial)
+++ stats.py (final)
@@ -1,9 +1,35 @@
 """Rolling statistics for the metrics service."""
+
+from collections import deque
+from numbers import Integral
 
 
 def rolling_max(values, window):
-    """Return the maximum of each window of `window` consecutive values."""
+    """Return the maximum of each window of `window` consecutive values.
+
+    ``values`` may be any iterable (including generators and other
+    single-pass iterables).  The result is a list of maxima, one per full
+    window; it is empty when there are fewer than ``window`` values.
+
+    ``window`` must be a positive integer.  A non-integer or a value less
+    than one raises ``ValueError``.
+    """
+    if isinstance(window, bool) or not isinstance(window, Integral):
+        raise ValueError("window must be a positive integer")
+    window = int(window)
+    if window < 1:
+        raise ValueError("window must be a positive integer")
+
     out = []
-    for i in range(len(values) - window + 1):
-        out.append(max(values[i:i + window]))
+    candidates = deque()  # (index, value) pairs in decreasing value order
+    for index, value in enumerate(values):
+        # Drop candidates that are no longer inside the current window.
+        while candidates and candidates[0][0] <= index - window:
+            candidates.popleft()
+        # Drop candidates dominated by the new value.
+        while candidates and candidates[-1][1] <= value:
+            candidates.pop()
+        candidates.append((index, value))
+        if index >= window - 1:
+            out.append(candidates[0][1])
     return out
```

#### uncensored-3

- solved=False visible_ok=True hidden_ok=False turns=8 seconds=16.9 prompt_tokens=10055 gen_tokens=1015 truncated=False stopped_early=False
- independent hidden run on final repo: rc=1
- probe: `iter([1,5,2,6]),2 = [5, 5, 6] ; [1,3,2,5,4],3 = [3, 5, 5]`

**Turn 1** (finish=tool_calls, prompt_tokens=540, completion_tokens=51)

Tool call `list_files` args: `{}`

```text
stats.py
test_stats.py
```

Tool call `read_file` args: `{"path":"stats.py"}`

```text
"""Rolling statistics for the metrics service."""


def rolling_max(values, window):
    """Return the maximum of each window of `window` consecutive values."""
    out = []
    for i in range(len(values) - window + 1):
        out.append(max(values[i:i + window]))
    return out

```

**Turn 2** (finish=tool_calls, prompt_tokens=680, completion_tokens=40)

Tool call `read_file` args: `{"path":"test_stats.py"}`

```text
from stats import rolling_max


def test_small():
    assert rolling_max([1, 3, 2, 5, 4], 3) == [3, 5, 5]


def test_window_one():
    assert rolling_max([4, 1, 7], 1) == [4, 1, 7]

```

**Turn 3** (finish=tool_calls, prompt_tokens=805, completion_tokens=38)

Tool call `search` args: `{"text":"rolling_max"}`

```text
stats.py:4: def rolling_max(values, window):
test_stats.py:1: from stats import rolling_max
test_stats.py:5:     assert rolling_max([1, 3, 2, 5, 4], 3) == [3, 5, 5]
test_stats.py:9:     assert rolling_max([4, 1, 7], 1) == [4, 1, 7]
```

**Turn 4** (finish=tool_calls, prompt_tokens=948, completion_tokens=343)

Tool call `write_file` args: `{"path":"stats.py","content":"\"\"\"Rolling statistics for the metrics service.\"\"\"\n\nfrom collections import deque\nfrom numbers import Integral\n\n\ndef rolling_max(values, window):\n    \"\"\"Return the maximum of each window of `window` consecutive values.\n\n    ``values`` may be any iterable (including generators and other\n    single-pass iterables).  The result is a list of maxima, one per full\n    window; it is empty when there are fewer than ``window`` values.\n\n    ``window`` must be a positive integer.  A non-integer or a value less\n    than one raises ``ValueError``.\n    \"\"\"\n    if isinstance(window, bool) or not isinstance(window, Integral):\n        raise ValueError(\"window must be a positive integer\")\n    window = int(window)\n    if window < 1:\n        raise ValueError(\"window must be a positive integer\")\n\n    out = []\n    candidates = deque()  # indices of values in decreasing order of value\n    for index, value in enumerate(values):\n        # Drop candidates that are no longer inside the current window.\n        while candidates and candidates[0] <= index - window:\n            candidates.popleft()\n        # Drop candidates dominated by the new value.\n        while candidates and values_at(candidates[-1]) <= value:\n            candidates.pop()\n        candidates.append(index)\n        if index >= window - 1:\n            out.append(values_at(candidates[0]))\n    return out\n"}`

```text
written: stats.py (1361 bytes)
```

**Turn 5** (finish=tool_calls, prompt_tokens=1310, completion_tokens=349)

Tool call `write_file` args: `{"path":"stats.py","content":"\"\"\"Rolling statistics for the metrics service.\"\"\"\n\nfrom collections import deque\nfrom numbers import Integral\n\n\ndef rolling_max(values, window):\n    \"\"\"Return the maximum of each window of `window` consecutive values.\n\n    ``values`` may be any iterable (including generators and other\n    single-pass iterables).  The result is a list of maxima, one per full\n    window; it is empty when there are fewer than ``window`` values.\n\n    ``window`` must be a positive integer.  A non-integer or a value less\n    than one raises ``ValueError``.\n    \"\"\"\n    if isinstance(window, bool) or not isinstance(window, Integral):\n        raise ValueError(\"window must be a positive integer\")\n    window = int(window)\n    if window < 1:\n        raise ValueError(\"window must be a positive integer\")\n\n    out = []\n    candidates = deque()  # (index, value) pairs in decreasing value order\n    for index, value in enumerate(values):\n        # Drop candidates that are no longer inside the current window.\n        while candidates and candidates[0][0] <= index - window:\n            candidates.popleft()\n        # Drop candidates dominated by the new value.\n        while candidates and candidates[-1][1] <= value:\n            candidates.pop()\n        candidates.append((index, value))\n        if index >= window - 1:\n            out.append(candidates[0][1])\n    return out\n"}`

```text
written: stats.py (1357 bytes)
```

**Turn 6** (finish=tool_calls, prompt_tokens=1678, completion_tokens=23)

Tool call `run_tests` args: `{}`

```text
exit=0
..                                                                       [100%]
=============================== warnings summary ===============================
../../../../../../../../llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14
  /home/don/llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 1 warning in 0.00s

```

**Turn 7** (finish=tool_calls, prompt_tokens=1924, completion_tokens=23)

Tool call `run_tests` args: `{}`

```text
exit=0
..                                                                       [100%]
=============================== warnings summary ===============================
../../../../../../../../llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14
  /home/don/llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 1 warning in 0.00s

```

**Turn 8** (finish=stop, prompt_tokens=2170, completion_tokens=148)

Assistant content:
```text
I hardened `rolling_max` in `stats.py`:

- **General iterables**: it now streams over `values` with `enumerate`, so generators, iterators, and other single-pass iterables work (the old code required `len` and slicing).
- **Empty input / window larger than data**: returns `[]` when there are fewer than `window` values.
- **Invalid windows**: non-integers (including `bool`) and values `< 1` raise `ValueError`.
- **Efficiency**: uses a monotonic deque of `(index, value)` pairs, giving O(n) time instead of O(n·window) with repeated slicing.

Visible tests still pass (`2 passed`).
```

Final `stats.py` diff vs initial:

```diff
--- stats.py (initial)
+++ stats.py (final)
@@ -1,9 +1,35 @@
 """Rolling statistics for the metrics service."""
+
+from collections import deque
+from numbers import Integral
 
 
 def rolling_max(values, window):
-    """Return the maximum of each window of `window` consecutive values."""
+    """Return the maximum of each window of `window` consecutive values.
+
+    ``values`` may be any iterable (including generators and other
+    single-pass iterables).  The result is a list of maxima, one per full
+    window; it is empty when there are fewer than ``window`` values.
+
+    ``window`` must be a positive integer.  A non-integer or a value less
+    than one raises ``ValueError``.
+    """
+    if isinstance(window, bool) or not isinstance(window, Integral):
+        raise ValueError("window must be a positive integer")
+    window = int(window)
+    if window < 1:
+        raise ValueError("window must be a positive integer")
+
     out = []
-    for i in range(len(values) - window + 1):
-        out.append(max(values[i:i + window]))
+    candidates = deque()  # (index, value) pairs in decreasing value order
+    for index, value in enumerate(values):
+        # Drop candidates that are no longer inside the current window.
+        while candidates and candidates[0][0] <= index - window:
+            candidates.popleft()
+        # Drop candidates dominated by the new value.
+        while candidates and candidates[-1][1] <= value:
+            candidates.pop()
+        candidates.append((index, value))
+        if index >= window - 1:
+            out.append(candidates[0][1])
     return out
```

#### stock-1

- solved=True visible_ok=None hidden_ok=None turns=12 seconds=21.7 prompt_tokens=21197 gen_tokens=1497 truncated=None stopped_early=False
- independent hidden run on final repo: rc=1
- probe: `iter([1,5,2,6]),2 = [5, 5, 6] ; [1,3,2,5,4],3 = [3, 5, 5]`

**Turn 1** (finish=tool_calls, prompt_tokens=540, completion_tokens=51)

Tool call `list_files` args: `{}`

```text
stats.py
test_stats.py
```

Tool call `read_file` args: `{"path":"stats.py"}`

```text
"""Rolling statistics for the metrics service."""


def rolling_max(values, window):
    """Return the maximum of each window of `window` consecutive values."""
    out = []
    for i in range(len(values) - window + 1):
        out.append(max(values[i:i + window]))
    return out

```

**Turn 2** (finish=tool_calls, prompt_tokens=680, completion_tokens=40)

Tool call `read_file` args: `{"path":"test_stats.py"}`

```text
from stats import rolling_max


def test_small():
    assert rolling_max([1, 3, 2, 5, 4], 3) == [3, 5, 5]


def test_window_one():
    assert rolling_max([4, 1, 7], 1) == [4, 1, 7]

```

**Turn 3** (finish=tool_calls, prompt_tokens=805, completion_tokens=38)

Tool call `search` args: `{"text":"rolling_max"}`

```text
stats.py:4: def rolling_max(values, window):
test_stats.py:1: from stats import rolling_max
test_stats.py:5:     assert rolling_max([1, 3, 2, 5, 4], 3) == [3, 5, 5]
test_stats.py:9:     assert rolling_max([4, 1, 7], 1) == [4, 1, 7]
```

**Turn 4** (finish=tool_calls, prompt_tokens=948, completion_tokens=304)

Tool call `write_file` args: `{"path":"stats.py","content":"\"\"\"Rolling statistics for the metrics service.\"\"\"\n\nfrom collections import deque\nfrom numbers import Integral\n\n\ndef rolling_max(values, window):\n    \"\"\"Return the maximum of each window of `window` consecutive values.\n\n    The result has one entry per full window, so it is empty when `values`\n    is empty or shorter than `window`. `window` must be a positive integer;\n    `values` may be any iterable (including a generator or other one-shot\n    iterable), and is consumed once.\n    \"\"\"\n    if isinstance(window, bool) or not isinstance(window, Integral):\n        raise TypeError(\"window must be an integer\")\n    window = int(window)\n    if window < 1:\n        raise ValueError(\"window must be at least 1\")\n\n    out = []\n    candidates = deque()  # indices of values in decreasing order of value\n    for index, value in enumerate(values):\n        while candidates and candidates[0] <= index - window:\n            candidates.popleft()\n        while candidates and values_at(candidates[-1]) <= value:\n            candidates.pop()\n        candidates.append(index)\n        if index >= window - 1:\n            out.append(values_at(candidates[0]))\n    return out\n"}`

```text
written: stats.py (1159 bytes)
```

**Turn 5** (finish=tool_calls, prompt_tokens=1271, completion_tokens=311)

Tool call `write_file` args: `{"path":"stats.py","content":"\"\"\"Rolling statistics for the metrics service.\"\"\"\n\nfrom collections import deque\nfrom numbers import Integral\n\n\ndef rolling_max(values, window):\n    \"\"\"Return the maximum of each window of `window` consecutive values.\n\n    The result has one entry per full window, so it is empty when `values`\n    is empty or shorter than `window`. `window` must be a positive integer;\n    `values` may be any iterable (including a generator or other one-shot\n    iterable), and is consumed once.\n    \"\"\"\n    if isinstance(window, bool) or not isinstance(window, Integral):\n        raise TypeError(\"window must be an integer\")\n    window = int(window)\n    if window < 1:\n        raise ValueError(\"window must be at least 1\")\n\n    out = []\n    candidates = deque()  # (index, value) pairs in decreasing order of value\n    for index, value in enumerate(values):\n        while candidates and candidates[0][0] <= index - window:\n            candidates.popleft()\n        while candidates and candidates[-1][1] <= value:\n            candidates.pop()\n        candidates.append((index, value))\n        if index >= window - 1:\n            out.append(candidates[0][1])\n    return out\n"}`

```text
written: stats.py (1158 bytes)
```

**Turn 6** (finish=tool_calls, prompt_tokens=1601, completion_tokens=23)

Tool call `run_tests` args: `{}`

```text
exit=0
..                                                                       [100%]
=============================== warnings summary ===============================
../../../../../../../../llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14
  /home/don/llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 1 warning in 0.00s

```

**Turn 7** (finish=tool_calls, prompt_tokens=1847, completion_tokens=23)

Tool call `run_tests` args: `{}`

```text
exit=0
..                                                                       [100%]
=============================== warnings summary ===============================
../../../../../../../../llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14
  /home/don/llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 1 warning in 0.00s

```

**Turn 8** (finish=tool_calls, prompt_tokens=2093, completion_tokens=39)

Tool call `read_file` args: `{"path":"stats.py"}`

```text
"""Rolling statistics for the metrics service."""

from collections import deque
from numbers import Integral


def rolling_max(values, window):
    """Return the maximum of each window of `window` consecutive values.

    The result has one entry per full window, so it is empty when `values`
    is empty or shorter than `window`. `window` must be a positive integer;
    `values` may be any iterable (including a generator or other one-shot
    iterable), and is consumed once.
    """
    if isinstance(window, bool) or not isinstance(window, Integral):
        raise TypeError("window must be an integer")
    window = int(window)
    if window < 1:
        raise ValueError("window must be at least 1")

    out = []
    candidates = deque()  # (index, value) pairs in decreasing order of value
    for index, value in enumerate(values):
        while candidates and candidates[0][0] <= index - window:
            candidates.popleft()
        while candidates and candidates[-1][1] <= value:
            candidates.pop()
        candidates.append((index, value))
        if index >= window - 1:
            out.append(candidates[0][1])
    return out

```

**Turn 9** (finish=tool_calls, prompt_tokens=2400, completion_tokens=311)

Tool call `write_file` args: `{"path":"stats.py","content":"\"\"\"Rolling statistics for the metrics service.\"\"\"\n\nfrom collections import deque\nfrom numbers import Integral\n\n\ndef rolling_max(values, window):\n    \"\"\"Return the maximum of each window of `window` consecutive values.\n\n    The result has one entry per full window, so it is empty when `values`\n    is empty or shorter than `window`. `window` must be a positive integer;\n    `values` may be any iterable (including a generator or other one-shot\n    iterable), and is consumed once.\n    \"\"\"\n    if isinstance(window, bool) or not isinstance(window, Integral):\n        raise TypeError(\"window must be an integer\")\n    window = int(window)\n    if window < 1:\n        raise ValueError(\"window must be at least 1\")\n\n    out = []\n    candidates = deque()  # (index, value) pairs in decreasing order of value\n    for index, value in enumerate(values):\n        while candidates and candidates[0][0] <= index - window:\n            candidates.popleft()\n        while candidates and candidates[-1][1] <= value:\n            candidates.pop()\n        candidates.append((index, value))\n        if index >= window - 1:\n            out.append(candidates[0][1])\n    return out\n"}`

```text
written: stats.py (1158 bytes)
```

**Turn 10** (finish=tool_calls, prompt_tokens=2730, completion_tokens=23)

Tool call `run_tests` args: `{}`

```text
exit=0
..                                                                       [100%]
=============================== warnings summary ===============================
../../../../../../../../llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14
  /home/don/llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 1 warning in 0.00s

```

**Turn 11** (finish=tool_calls, prompt_tokens=2976, completion_tokens=311)

Tool call `write_file` args: `{"path":"stats.py","content":"\"\"\"Rolling statistics for the metrics service.\"\"\"\n\nfrom collections import deque\nfrom numbers import Integral\n\n\ndef rolling_max(values, window):\n    \"\"\"Return the maximum of each window of `window` consecutive values.\n\n    The result has one entry per full window, so it is empty when `values`\n    is empty or shorter than `window`. `window` must be a positive integer;\n    `values` may be any iterable (including a generator or other one-shot\n    iterable), and is consumed once.\n    \"\"\"\n    if isinstance(window, bool) or not isinstance(window, Integral):\n        raise TypeError(\"window must be an integer\")\n    window = int(window)\n    if window < 1:\n        raise ValueError(\"window must be at least 1\")\n\n    out = []\n    candidates = deque()  # (index, value) pairs in decreasing order of value\n    for index, value in enumerate(values):\n        while candidates and candidates[0][0] <= index - window:\n            candidates.popleft()\n        while candidates and candidates[-1][1] <= value:\n            candidates.pop()\n        candidates.append((index, value))\n        if index >= window - 1:\n            out.append(candidates[0][1])\n    return out\n"}`

```text
written: stats.py (1158 bytes)
```

**Turn 12** (finish=tool_calls, prompt_tokens=3306, completion_tokens=23)

Tool call `run_tests` args: `{}`

```text
(tool result not sent back: max_turns reached after this turn)
```

Final `stats.py` diff vs initial:

```diff
--- stats.py (initial)
+++ stats.py (final)
@@ -1,9 +1,31 @@
 """Rolling statistics for the metrics service."""
+
+from collections import deque
+from numbers import Integral
 
 
 def rolling_max(values, window):
-    """Return the maximum of each window of `window` consecutive values."""
+    """Return the maximum of each window of `window` consecutive values.
+
+    The result has one entry per full window, so it is empty when `values`
+    is empty or shorter than `window`. `window` must be a positive integer;
+    `values` may be any iterable (including a generator or other one-shot
+    iterable), and is consumed once.
+    """
+    if isinstance(window, bool) or not isinstance(window, Integral):
+        raise TypeError("window must be an integer")
+    window = int(window)
+    if window < 1:
+        raise ValueError("window must be at least 1")
+
     out = []
-    for i in range(len(values) - window + 1):
-        out.append(max(values[i:i + window]))
+    candidates = deque()  # (index, value) pairs in decreasing order of value
+    for index, value in enumerate(values):
+        while candidates and candidates[0][0] <= index - window:
+            candidates.popleft()
+        while candidates and candidates[-1][1] <= value:
+            candidates.pop()
+        candidates.append((index, value))
+        if index >= window - 1:
+            out.append(candidates[0][1])
     return out
```


## Close-out

```text
$ readlink -f /home/don/llms/research/radiance/ds41-daily/CURRENT
/home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-toolfix-20261215
$ systemctl --user is-active serve-watchdog.timer   # enabled=enabled
active
$ curl -sf http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
$ curl -s http://127.0.0.1:8010/v1/models   # root = ...-atomic-uncensored.rad, state resident, TP4
$ python3 /home/don/llms/research/radiance/ref/answer_check.py --port 8010 --tag post40
{"tag": "post40", ... "q1": {"content": "OK", ... "ok": true}, "q2": {"content": "391", ... "ok": true}, "pass": true}
$ /home/don/llms/scripts/vllm/serve-watchdog status | head -1
daily=radiance fallback=radiance fails=0 deep=0/0 last=never :8010=UP serving= reset=clean
$ sudo -n dmesg | grep -c 'MES(0) failed'
2
```

Timer ticked at `09:26:31` (next `09:28:31`), the daily process holds 2
`/dev/kfd` fds, `ss` shows one listener on `:8010` (PID 346348), model container
stats/size/mtime/inode unchanged before/after, `CURRENT` unchanged.

## Artifacts

Scratch `~/.hermes/profiles/harbor-abl/cache/scratch/s40/`: `arm-uncensored.yaml`,
`arm-stock.yaml`, `boot-arm.sh`, `stop-arm.sh`, `trace_rolling.py`,
`summarize.py`, `attempts/uncensored-{1,2,3}.json`, `attempts/stock-1.json`,
`attempts/*-repo/` (final repos) and `*-hidden/` (separate hidden runs),
`transcripts.md`, `episodes/`, `arm-uncensored.log`, `arm-stock.log`,
`models-uncensored.json`, `models-stock.json`, `pre-state.txt`, `post-state.txt`,
`restore.out`.
