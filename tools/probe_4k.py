#!/usr/bin/env python3
"""4k-prompt 8-stream TTFT probe: 8 parallel /v1/chat/completions, ~4k-token prompts,
128 output tokens, plus a single-stream chunk-spanning md5 check (greedy).

Usage:
  probe_4k.py --endpoint http://127.0.0.1:8020/v1 --workers 8 --requests 16 \
      --prompt-tokens 4000 --max-tokens 128 --out out/4k_arm.json [--single-md5]
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import random
import statistics
import threading
import time
import urllib.parse

FILLER = (
    "The market square opened early and the bakers carried trays of warm bread past the "
    "fountain while the clock tower counted the slow minutes of the morning. "
)


def make_text(target_tokens: int, salt: str) -> str:
    # ~4 chars per token for English prose; calibrate via usage.prompt_tokens.
    chars = target_tokens * 4
    body = (FILLER * (chars // len(FILLER) + 1))[:chars]
    tail = "\n\nSummarize the passage above in one short paragraph."
    return f"[bb:{salt}] " + body + tail


def stream_one(endpoint: str, model: str, messages: list[dict], *,
               max_tokens: int, temperature: float, top_p: float, top_k: int,
               timeout: float) -> dict:
    u = urllib.parse.urlparse(endpoint.rstrip("/") + "/chat/completions")
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature == 0.0:
        payload["seed"] = 0
    rec = {"ok": False}
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.perf_counter()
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
    rec["wall_ms"] = (time.perf_counter() - t0) * 1000.0
    rec["finish_reason"] = finish
    rec["text"] = "".join(text)
    rec["md5"] = hashlib.md5(rec["text"].encode()).hexdigest()
    rec["n_chunks"] = len(chunk_times)
    if chunk_times:
        rec["ttft_ms"] = (chunk_times[0] - t0) * 1000.0
        comp = (usage or {}).get("completion_tokens")
        if comp and comp > 1 and chunk_times[-1] > chunk_times[0]:
            rec["decode_tps"] = (comp - 1) / (chunk_times[-1] - chunk_times[0])
        if len(chunk_times) > 1:
            rec["first_decode_ms"] = (chunk_times[1] - chunk_times[0]) * 1000.0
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


def q(vals: list[float]) -> dict:
    if not vals:
        return {}
    v = sorted(vals)

    def at(p):
        k = int(-(-p * len(v) // 1))
        return v[max(0, min(k - 1, len(v) - 1))]

    return {"n": len(v), "min": round(v[0], 1), "p50": round(at(0.5), 1),
            "p90": round(at(0.9), 1), "p99": round(at(0.99), 1),
            "max": round(v[-1], 1), "mean": round(statistics.fmean(v), 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8020/v1")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--prompt-tokens", type=int, default=5300)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--single-md5", action="store_true")
    ap.add_argument("--md5-tokens", type=int, default=11000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    arm = {"endpoint": a.endpoint, "workers": a.workers, "requests": a.requests,
           "prompt_target": a.prompt_tokens, "max_tokens": a.max_tokens, "reqs": []}
    recs: list[dict | None] = [None] * a.requests
    next_idx = [0]
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                i = next_idx[0]
                if i >= a.requests:
                    return
                next_idx[0] += 1
            salt = f"{i:02d}fix"
            msgs = [{"role": "user", "content": make_text(a.prompt_tokens, salt)}]
            r = stream_one(a.endpoint, a.model, msgs, max_tokens=a.max_tokens,
                           temperature=a.temperature, top_p=0.95, top_k=20, timeout=600.0)
            r["idx"] = i
            r["salt"] = salt
            recs[i] = r

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(a.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    arm["wall_s"] = time.perf_counter() - t0

    # fixed prompts for the single-stream md5 check (prefill chunk-spanning > 6144 tok)
    if a.single_md5:
        arm["single"] = []
        for name, toks, mt in [("p4k", a.prompt_tokens, 8),
                               ("p4k_dec", a.prompt_tokens, 256),
                               ("p8k_span", a.md5_tokens, 16)]:
            msgs = [{"role": "user", "content": make_text(toks, "md5fixed")}]
            reps = []
            for _ in range(2):
                r = stream_one(a.endpoint, a.model, msgs, max_tokens=mt,
                               temperature=0.0, top_p=1.0, top_k=0, timeout=600.0)
                reps.append({k: r.get(k) for k in
                             ("ok", "prompt_tokens", "completion_tokens", "md5", "text",
                              "srv_prompt_ms", "srv_predicted_ms", "srv_predicted_tps",
                              "ttft_ms", "decode_tps", "finish_reason")})
            arm["single"].append({"name": name, "reps": reps})

    arm["reqs"] = recs
    with open(a.out, "w") as f:
        json.dump(arm, f, indent=1)
    ok = [r for r in recs if r and r["ok"]]
    print(f"ok={len(ok)}/{a.requests} wall={arm['wall_s']:.1f}s "
          f"prompt_tok_p50={q([r.get('prompt_tokens') or 0 for r in ok]).get('p50')}")
    print(" ttft_ms   ", q([r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]))
    print(" srv_ttft  ", q([r["srv_ttft_ms"] for r in ok if r.get("srv_ttft_ms") is not None]))
    print(" prefill_ms", q([r["srv_prompt_ms"] for r in ok if r.get("srv_prompt_ms") is not None]))
    print(" queue_ms  ", q([r["queue_ms"] for r in ok if r.get("queue_ms") is not None]))
    print(" decode_tps", q([r["decode_tps"] for r in ok if r.get("decode_tps") is not None]))
    if arm.get("single"):
        for s in arm["single"]:
            for i, r in enumerate(s["reps"]):
                print(f" single {s['name']} rep{i}: prompt_tok={r.get('prompt_tokens')} "
                      f"md5={r.get('md5')} ok={r.get('ok')} pred_ms={r.get('srv_predicted_ms')} "
                      f"prompt_ms={r.get('srv_prompt_ms')} tps={r.get('srv_predicted_tps')}")
    if len(ok) < len(recs):
        for r in recs:
            if r and not r["ok"]:
                print(" err:", r.get("idx"), r.get("error"), r.get("finish_reason"))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
