#!/usr/bin/env python3
"""L8 TTFT tail probe: BetterBench's concurrency-sweep traffic with the server's own timings.

Replicates betterbench.runner.concurrency_sweep (corpus order, `[bb:<nonce>] ` salt,
max_tokens per prompt, N concurrent clients, 48 requests, next request starts when one
finishes) and records each request's engine timings from the response's final chunk:

    timings.ttft_ms   = request received -> first token  (queue + prefill)
    timings.prompt_ms = scheduler admitted -> first token (prefill only)
    queue_ms          = timings.ttft_ms - timings.prompt_ms

Those are the same Sink timestamps (t_start_ns, t_admitted_ns, t_first_token_ns) that
--diagnose's RequestTiming copies (core/diag/diagnose.h), so this is the diag attribution
on the HTTP traffic itself.  Also records BetterBench's client-side ttft/decode_tps for the
paired A/B bars.

Usage:
  probe_l8_ttft.py --endpoint http://192.168.1.165:8020/v1 --corpus-dir CORPUS \
      --levels 1,2,4,8 --requests 48 --out results.json
  probe_l8_ttft.py ... --n1-reps 3 --n1-max-tokens 256
"""
from __future__ import annotations

import argparse
import http.client
import json
import random
import statistics
import threading
import time
import urllib.parse


def load_corpus(corpus_dir: str) -> list[dict]:
    import glob
    import os

    flat = []
    for f in sorted(glob.glob(os.path.join(corpus_dir, "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            flat.append(json.loads(line))
    if not flat:
        raise SystemExit(f"no prompts in {corpus_dir}")
    return flat


def with_nonce(messages: list[dict], nonce: str) -> list[dict]:
    msgs = [dict(m) for m in messages]
    for m in msgs:
        if m.get("role") == "user":
            m["content"] = f"[bb:{nonce}] " + str(m["content"])
            return msgs
    msgs.insert(0, {"role": "user", "content": f"[bb:{nonce}]"})
    return msgs


def stream_one(endpoint: str, model: str, prompt: dict, *, max_tokens: int,
               temperature: float, top_p: float, top_k: int, timeout: float) -> dict:
    u = urllib.parse.urlparse(endpoint.rstrip("/") + "/chat/completions")
    payload = {
        "model": model,
        "messages": with_nonce(prompt["messages"], f"{random.randrange(16**8):08x}"),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    rec = {
        "prompt_id": prompt.get("id", ""),
        "category": prompt.get("category", ""),
        "max_tokens": max_tokens,
        "ok": False,
    }
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.perf_counter()
    rec["t_start"] = t0
    chunk_times: list[float] = []
    usage = None
    timings = None
    finish = None
    text = []
    try:
        conn.request("POST", u.path, json.dumps(payload),
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        if resp.status != 200:
            rec["error"] = f"HTTP {resp.status}: {resp.read()[:300].decode('utf-8', 'replace')}"
            return rec
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            delta = ch.get("delta") or {}
            content = delta.get("content")
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(content, str) and content:
                text.append(content)
                chunk_times.append(time.perf_counter())
            elif isinstance(reasoning, str) and reasoning:
                text.append(reasoning)
                chunk_times.append(time.perf_counter())
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec
    finally:
        try:
            conn.close()
        except Exception:
            pass
    t_end = time.perf_counter()
    rec["t_end"] = t_end
    rec["wall_ms"] = (t_end - t0) * 1000.0
    rec["finish_reason"] = finish
    rec["text_head"] = "".join(text)[:120]
    if chunk_times:
        comp = (usage or {}).get("completion_tokens")
        rec["ttft_ms"] = (chunk_times[0] - t0) * 1000.0
        rec["n_chunks"] = len(chunk_times)
        if comp and comp > 1 and chunk_times[-1] > chunk_times[0]:
            rec["decode_tps"] = (comp - 1) / (chunk_times[-1] - chunk_times[0])
    if usage:
        rec["prompt_tokens"] = usage.get("prompt_tokens")
        rec["completion_tokens"] = usage.get("completion_tokens")
    if timings:
        rec["srv_ttft_ms"] = timings.get("ttft_ms")
        rec["srv_prompt_ms"] = timings.get("prompt_ms")
        rec["srv_predicted_ms"] = timings.get("predicted_ms")
        rec["srv_predicted_tps"] = timings.get("predicted_per_second")
        if rec.get("srv_ttft_ms") is not None and rec.get("srv_prompt_ms") is not None:
            rec["queue_ms"] = rec["srv_ttft_ms"] - rec["srv_prompt_ms"]
    rec["ok"] = finish in ("stop", "length", "tool_calls") and bool(chunk_times)
    return rec


def sweep_level(endpoint: str, model: str, flat: list[dict], level: int,
                requests: int, temperature: float, top_p: float, top_k: int,
                timeout: float) -> dict:
    recs: list[dict | None] = [None] * requests
    next_idx = [0]
    lock = threading.Lock()
    errors: list[str] = []
    t0 = time.perf_counter()

    def worker():
        while True:
            with lock:
                i = next_idx[0]
                if i >= requests:
                    return
                next_idx[0] += 1
            p = flat[i % len(flat)]
            r = stream_one(endpoint, model, p, max_tokens=int(p.get("max_tokens", 512)),
                           temperature=temperature, top_p=top_p, top_k=top_k, timeout=timeout)
            r["idx"] = i
            recs[i] = r
            if not r["ok"]:
                with lock:
                    errors.append(f"req {i} {p.get('id')}: {r.get('error') or r.get('finish_reason')}")

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(level)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    ok = [r for r in recs if r and r["ok"]]
    comp = sum(r.get("completion_tokens") or 0 for r in ok)
    return {
        "level": level,
        "requests": requests,
        "ok": len(ok),
        "wall_s": wall,
        "aggregate_tps": (comp / wall) if wall else 0.0,
        "errors": errors,
        "reqs": recs,
    }


def q(vals: list[float]) -> dict:
    if not vals:
        return {}
    v = sorted(vals)

    def at(p):
        k = int(-(-p * len(v) // 1))
        return v[max(0, min(k - 1, len(v) - 1))]

    return {
        "n": len(v),
        "min": round(v[0], 2),
        "p50": round(at(0.50), 2),
        "p90": round(at(0.90), 2),
        "p99": round(at(0.99), 2),
        "max": round(v[-1], 2),
        "mean": round(statistics.fmean(v), 2),
    }


def summarize(arm: dict) -> None:
    for lv in arm["levels"]:
        ok = [r for r in lv["reqs"] if r and r["ok"]]
        ttft = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
        srv_ttft = [r["srv_ttft_ms"] for r in ok if r.get("srv_ttft_ms") is not None]
        pref = [r["srv_prompt_ms"] for r in ok if r.get("srv_prompt_ms") is not None]
        queue = [r["queue_ms"] for r in ok if r.get("queue_ms") is not None]
        dec = [r["decode_tps"] for r in ok if r.get("decode_tps") is not None]
        print(f"\nL{lv['level']} ok={lv['ok']}/{lv['requests']} wall={lv['wall_s']:.1f}s "
              f"aggregate={lv['aggregate_tps']:.1f} tok/s")
        print(f"  client ttft  {q(ttft)}")
        print(f"  server ttft  {q(srv_ttft)}")
        print(f"  prefill ms   {q(pref)}")
        print(f"  queue ms     {q(queue)}")
        print(f"  decode tok/s {q(dec)}")
        slow = sorted(ok, key=lambda r: -(r.get("srv_ttft_ms") or 0))[:12]
        print("  slowest: idx pid prompt_tok max_tok queue_ms prefill_ms ttft_ms comp dec_tps")
        for r in slow:
            if (r.get("srv_ttft_ms") or 0) < 1000:
                continue
            print(f"    {r['idx']:2d} {r['prompt_id']:26s} {r.get('prompt_tokens') or 0:5d} "
                  f"{r['max_tokens']:4d} {r.get('queue_ms', -1):9.1f} {r.get('srv_prompt_ms', -1):8.1f} "
                  f"{r.get('srv_ttft_ms', -1):8.1f} {r.get('completion_tokens') or 0:4d} "
                  f"{(r.get('decode_tps') or 0):6.1f}")
        if lv["errors"]:
            print(f"  errors: {lv['errors'][:5]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://192.168.1.165:8020/v1")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--corpus-dir", default="/home/don/llms/vendor/betterbench/corpus/v1")
    ap.add_argument("--levels", default="1,2,4,8")
    ap.add_argument("--requests", type=int, default=48)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--n1-reps", type=int, default=0)
    ap.add_argument("--n1-max-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    flat = load_corpus(a.corpus_dir)
    arm = {"endpoint": a.endpoint, "model": a.model, "requests": a.requests, "levels": [],
           "n1": []}
    for lv in [int(x) for x in a.levels.split(",") if x.strip()]:
        print(f"[probe] L{lv}: {a.requests} requests", flush=True)
        arm["levels"].append(sweep_level(a.endpoint, a.model, flat, lv, a.requests,
                                         a.temperature, a.top_p, a.top_k, a.timeout))
    for rep in range(a.n1_reps):
        p = flat[0]
        r = stream_one(a.endpoint, a.model, p, max_tokens=a.n1_max_tokens,
                       temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                       timeout=a.timeout)
        r["rep"] = rep
        arm["n1"].append(r)
        print(f"[probe] n1 rep {rep}: ok={r['ok']} decode_tps={r.get('decode_tps')} "
              f"ttft={r.get('srv_ttft_ms')} finish={r.get('finish_reason')}", flush=True)
    with open(a.out, "w") as f:
        json.dump(arm, f, indent=1)
    summarize(arm)
    if arm["n1"]:
        dec = [r["decode_tps"] for r in arm["n1"] if r.get("decode_tps")]
        print(f"\nN=1 decode tok/s: {q(dec)}")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
