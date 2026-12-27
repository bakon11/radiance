#!/usr/bin/env python3
"""Read a GGUF's per-tensor type map from its headers only.

For a split GGUF on Hugging Face this fetches each shard's header with HTTP Range
requests (the metadata KV block of shard 1 plus each shard's tensor-info table), never
the tensor data. The result is a checked JSON document: per-tensor GGML type, shape and
shard, global type counts, per-layer attention / shared-expert / routed-expert / Engram
type summaries, validation checks, and the exact number of bytes read versus the shard
sizes. Local files work the same way (`--local`).

The parser is general: no model name or layer count is hard-coded. GGML type table
matches core/text/gguf.cpp (llama.cpp 06938ac12 enum, plus mxfp4/nvfp4).
"""
import argparse
import collections
import json
import os
import re
import struct
import sys
import urllib.parse
import urllib.request

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

# ggml_type enum -> (name, block values, block bytes)
GGML_TYPES = {
    0: ("f32", 1, 4),
    1: ("f16", 1, 2),
    2: ("q4_0", 32, 18),
    3: ("q4_1", 32, 20),
    6: ("q5_0", 32, 22),
    7: ("q5_1", 32, 24),
    8: ("q8_0", 32, 34),
    9: ("q8_1", 32, 36),
    10: ("q2_K", 256, 84),
    11: ("q3_K", 256, 110),
    12: ("q4_K", 256, 144),
    13: ("q5_K", 256, 176),
    14: ("q6_K", 256, 210),
    15: ("q8_K", 256, 292),
    16: ("iq2_xxs", 256, 66),
    17: ("iq2_xs", 256, 74),
    18: ("iq3_xxs", 256, 98),
    19: ("iq1_s", 256, 50),
    20: ("iq4_nl", 32, 18),
    21: ("iq3_s", 256, 110),
    22: ("iq2_s", 256, 82),
    23: ("iq4_xs", 256, 136),
    24: ("i8", 1, 1),
    25: ("i16", 1, 2),
    26: ("i32", 1, 4),
    27: ("i64", 1, 8),
    28: ("f64", 1, 8),
    29: ("iq1_m", 256, 56),
    30: ("bf16", 1, 2),
    34: ("tq1_0", 256, 54),
    35: ("tq2_0", 256, 66),
    39: ("mxfp4", 32, 17),
    40: ("nvfp4", 64, 36),
    41: ("q1_0", 128, 18),
    42: ("rad4_q8", 32, 34),
    43: ("rad4_q4", 32, 20),
    44: ("rad4_q4k", 256, 144),
}

# GGUF metadata value types
SCALAR = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
          6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
STR, ARRAY = 8, 9


class NeedMoreData(Exception):
    pass


class HeaderSource:
    """A contiguous byte window fetched incrementally (HTTP range or local file)."""

    def __init__(self, url=None, path=None):
        self.url = url
        self.path = path
        self.buf = bytearray()
        self.size = None
        self.requests = []
        if path is not None:
            self.size = os.path.getsize(path)
            self._fh = open(path, "rb")
        else:
            self._fh = None

    def _fetch(self, start, end):
        """Fetch bytes [start, end) and append (must be contiguous with buf)."""
        assert start == len(self.buf), (start, len(self.buf))
        if end <= start:
            return b""
        if self.path is not None:
            self._fh.seek(start)
            data = self._fh.read(end - start)
            self.requests.append((start, end - 1, len(data)))
            return data
        # end may be None: ask for start..end-1; a small suffix preserves range support.
        req = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (start, end - 1)})
        with urllib.request.urlopen(req, timeout=120) as r:
            status = r.status
            cr = r.headers.get("Content-Range")
            data = r.read()
        if status != 206 or not cr or not cr.startswith("bytes "):
            raise RuntimeError("expected 206 Content-Range from %s, got %s %r" %
                               (self.url, status, cr))
        span, total = cr[6:].split("/")
        first, last = (int(x) for x in span.split("-"))
        if first != start:
            raise RuntimeError("server returned range %s, wanted %d-%d" % (cr, start, end - 1))
        self.size = int(total)
        self.requests.append((start, start + len(data) - 1, len(data)))
        # Requested end may be past EOF only if caller asked; trim.
        return data[: max(0, min(len(data), end - start))]

    def ensure(self, n):
        """Make at least n bytes available (n may grow to the file size)."""
        if self.size is not None:
            n = min(n, self.size)
        if len(self.buf) >= n:
            return
        have = len(self.buf)
        # First read is one 64 KiB probe; then double until the header parses. Every
        # fetch is contiguous with the previous one, so no byte is read twice.
        target = max(n, have * 2 if have else 65536)
        if self.size is not None:
            target = min(target, self.size)
        data = self._fetch(have, target)
        self.buf.extend(data)

    def bytes(self, off, n):
        if off + n > len(self.buf):
            self.ensure(off + n)
        if off + n > len(self.buf):
            raise NeedMoreData((off, n))
        return bytes(self.buf[off:off + n])

    def close(self):
        if self._fh is not None:
            self._fh.close()

    def bytes_read(self):
        return sum(x[2] for x in self.requests)

    def close_file(self):
        self.close()


class Reader:
    def __init__(self, src):
        self.src = src
        self.o = 0

    def take(self, n):
        b = self.src.bytes(self.o, n)
        self.o += n
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        n = self.u64()
        b = self.take(n)
        return b.decode("utf-8", "replace")

    def value(self, t):
        if t in SCALAR:
            fmt, sz = SCALAR[t]
            return struct.unpack("<" + fmt, self.take(sz))[0]
        if t == STR:
            return self.string()
        if t == ARRAY:
            at = self.u32()
            n = self.u64()
            # Skip large arrays (tokenizer vocab) unless they are small metadata arrays we keep.
            if at == STR:
                if n > 64:
                    self.skip_str_array(n)
                    return {"array_of": "string", "count": n, "skipped": True}
                return [self.string() for _ in range(n)]
            if at in SCALAR:
                fmt, sz = SCALAR[at]
                raw = self.take(sz * n)
                vals = list(struct.unpack("<" + fmt * n, raw)) if n else []
                return vals
            raise RuntimeError("unsupported array element type %d" % at)
        raise RuntimeError("unsupported GGUF value type %d" % t)

    def skip_str_array(self, n):
        for _ in range(n):
            ln = self.u64()
            self.o += ln


def parse_shard(src):
    r = Reader(src)
    magic = r.u32()
    if magic != GGUF_MAGIC:
        raise RuntimeError("not a GGUF file (magic %#x)" % magic)
    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    kvs = {}
    for _ in range(n_kv):
        key = r.string()
        t = r.u32()
        kvs[key] = r.value(t)
    header_kv_end = r.o
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        gtype = r.u32()
        offset = r.u64()
        tensors.append({"name": name, "dims": dims, "ggml_type": gtype, "offset": offset})
    header_end = r.o
    alignment = int(kvs.get("general.alignment", DEFAULT_ALIGNMENT))
    if alignment <= 0 or alignment & (alignment - 1):
        raise RuntimeError("bad alignment %d" % alignment)
    data_start = (header_end + alignment - 1) // alignment * alignment
    return {
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "kvs": kvs,
        "tensors": tensors,
        "header_kv_end": header_kv_end,
        "header_end": header_end,
        "data_start": data_start,
        "alignment": alignment,
    }


def parse_shard_retrying(src):
    """Parse with incremental reads: a truncated header raises NeedMoreData."""
    while True:
        try:
            return parse_shard(src)
        except NeedMoreData:
            have = len(src.buf)
            if src.size is not None and have >= src.size:
                raise
            if src.size is not None:
                nxt = min(src.size, max(have * 2, 65536))
            else:
                nxt = max(have * 2, 65536)
            src.ensure(nxt)


def hf_tree(repo, revision):
    url = "https://huggingface.co/api/models/%s/tree/%s?recursive=true" % (
        urllib.parse.quote(repo, safe="/"), urllib.parse.quote(revision, safe=""))
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def hf_file_url(repo, revision, path):
    return "https://huggingface.co/%s/resolve/%s/%s" % (
        urllib.parse.quote(repo, safe="/"), urllib.parse.quote(revision, safe=""),
        urllib.parse.quote(path, safe="/"))


def classify(name):
    m = re.match(r"blk\.(\d+)\.(.*)$", name)
    if not m:
        return None, None
    layer, rest = int(m.group(1)), m.group(2)
    if rest.startswith("attn_"):
        return layer, "attention"
    if "_shexp" in rest:
        return layer, "shared"
    if "_exps" in rest:
        return layer, "expert"
    if rest.startswith("engram_"):
        return layer, "engram"
    return layer, "other"


def tensor_bytes(dims, gtype):
    if gtype not in GGML_TYPES:
        raise RuntimeError("unknown ggml type %d" % gtype)
    name, blck, tsz = GGML_TYPES[gtype]
    numel = 1
    for d in dims:
        numel *= d
    if numel % blck:
        raise RuntimeError("tensor elements %d not divisible by block %d for %s" %
                           (numel, blck, name))
    return numel // blck * tsz


def summarize(tensors_by_name):
    type_counts = collections.Counter()
    layers = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    expert_proj = collections.defaultdict(dict)
    for name, t in tensors_by_name.items():
        tname = GGML_TYPES[t["ggml_type"]][0]
        type_counts[tname] += 1
        layer, cat = classify(name)
        if layer is None:
            continue
        layers[layer][cat][tname] += 1
        if cat == "expert":
            m = re.match(r"blk\.\d+\.ffn_(gate|up|down)_exps\.weight$", name)
            if m:
                expert_proj[layer][m.group(1)] = tname
    out = {}
    for layer in sorted(layers):
        out[str(layer)] = {cat: dict(sorted(c.items())) for cat, c in sorted(layers[layer].items())}
        if layer in expert_proj:
            out[str(layer)]["expert_projections"] = dict(sorted(expert_proj[layer].items()))
    return type_counts, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", help="Hugging Face model repo, e.g. org/name")
    ap.add_argument("--subdir", default="", help="directory in the repo holding the GGUF shards")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--files", nargs="*", default=None,
                    help="explicit local paths or URLs (overrides --repo/--subdir)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = []
    if args.files:
        for f in args.files:
            if re.match(r"https?://", f):
                items.append({"path": f.rsplit("/", 1)[-1], "url": f, "size": None})
            else:
                items.append({"path": f, "file": f, "size": os.path.getsize(f)})
    else:
        if not args.repo:
            ap.error("--repo or --files is required")
        tree = hf_tree(args.repo, args.revision)
        prefix = args.subdir.rstrip("/") + "/" if args.subdir else ""
        for e in tree:
            if e.get("type") != "file":
                continue
            p = e.get("path", "")
            if not p.startswith(prefix):
                continue
            if not p.lower().endswith(".gguf"):
                continue
            rel = p[len(prefix):]
            if "/" in rel:
                continue
            items.append({"path": p, "url": hf_file_url(args.repo, args.revision, p),
                          "size": e.get("size")})
        if not items:
            ap.error("no .gguf files found under %r" % args.subdir)
    items.sort(key=lambda x: x["path"])

    shards = []
    all_tensors = {}
    first_meta_kvs = None
    duplicate_names = []
    total_file_bytes = 0
    total_read = 0
    requests = 0
    checks = {}
    split_count = None
    split_tensors_count = None
    arch = None
    quantized_by = None
    format_version = None
    quant_version = None
    errors = []

    for it in items:
        if "file" in it:
            src = HeaderSource(path=it["file"])
        else:
            src = HeaderSource(url=it["url"])
        try:
            info = parse_shard_retrying(src)
            read = src.bytes_read()
            fsize = src.size
        finally:
            src.close()
        total_read += read
        requests += len(src.requests)
        total_file_bytes += fsize or 0
        kvs = info["kvs"]
        if first_meta_kvs is None and "general.architecture" in kvs:
            first_meta_kvs = kvs
        if format_version is None:
            format_version = info["version"]
        elif format_version != info["version"]:
            errors.append("version mismatch in %s" % it["path"])
        if kvs.get("general.architecture") is not None:
            if arch is None:
                arch = kvs["general.architecture"]
            elif arch != kvs["general.architecture"]:
                errors.append("architecture mismatch in %s" % it["path"])
        if kvs.get("general.quantized_by") is not None:
            quantized_by = quantized_by or kvs["general.quantized_by"]
        if kvs.get("general.quantization_version") is not None:
            qv = kvs["general.quantization_version"]
            if quant_version is None:
                quant_version = qv
            elif quant_version != qv:
                errors.append("quantization_version mismatch in %s" % it["path"])
        sc = kvs.get("split.count")
        sn = kvs.get("split.no")
        stc = kvs.get("split.tensors.count")
        if sc is None or sn is None:
            errors.append("%s has no split.no/split.count" % it["path"])
        else:
            if split_count is None:
                split_count = int(sc)
            elif split_count != int(sc):
                errors.append("split.count mismatch in %s" % it["path"])
        if stc is not None:
            if split_tensors_count is None:
                split_tensors_count = int(stc)
            elif split_tensors_count != int(stc):
                errors.append("split.tensors.count mismatch in %s" % it["path"])

        alignment = info["alignment"]
        data_start = info["data_start"]
        for t in info["tensors"]:
            nbytes = tensor_bytes(t["dims"], t["ggml_type"])
            if t["ggml_type"] not in GGML_TYPES:
                errors.append("unknown type on %s" % t["name"])
            if t["offset"] % alignment:
                errors.append("misaligned offset on %s" % t["name"])
            if data_start + t["offset"] + nbytes > fsize:
                errors.append("%s extends past %s (%d > %d)" %
                              (t["name"], it["path"], data_start + t["offset"] + nbytes, fsize))
            entry = {
                "shard": it["path"],
                "ggml_type": t["ggml_type"],
                "type": GGML_TYPES.get(t["ggml_type"], ("unknown_%d" % t["ggml_type"],))[0],
                "dims": t["dims"],
                "nbytes": nbytes,
                "offset": t["offset"],
            }
            if t["name"] in all_tensors:
                duplicate_names.append(t["name"])
            all_tensors[t["name"]] = entry
        shards.append({
            "path": it["path"],
            "size": fsize,
            "split_no": int(sn) if sn is not None else None,
            "split_count": int(sc) if sc is not None else None,
            "n_tensors": info["n_tensors"],
            "header_kv_end": info["header_kv_end"],
            "header_end": info["header_end"],
            "data_start": data_start,
            "alignment": alignment,
            "bytes_read": read,
            "range_requests": [list(x) for x in src.requests],
        })

    # Split completeness / ordering checks.
    nos = sorted(s["split_no"] for s in shards if s["split_no"] is not None)
    checks["split_no_covers_0_to_count_minus_1"] = (
        split_count is not None and nos == list(range(split_count)))
    checks["shard_file_count_matches_split_count"] = (
        split_count is not None and len(shards) == split_count)
    checks["tensor_count_equals_split_tensors_count"] = (
        split_tensors_count is not None and len(all_tensors) == split_tensors_count)
    checks["no_duplicate_tensor_names"] = not duplicate_names
    checks["no_parse_errors"] = not errors
    # Shard 1 of a split GGUF can be metadata-only (n_tensors == 0) and is read in
    # full by design; every shard that carries tensors must be read only up to its
    # tensor-info header, never its weight data.
    checks["header_only_no_full_shard_read"] = (
        all(s["bytes_read"] <= s["size"] for s in shards) and
        all(s["bytes_read"] < s["size"] for s in shards if s["n_tensors"] > 0) and
        total_read < total_file_bytes)

    type_counts, layer_summary = summarize(all_tensors)

    # Metadata of interest: split/quant settings and tensor-count keys (no tokenizer arrays).
    meta = {}
    meta_keys = ["general.architecture", "general.name", "general.basename",
                 "general.size_label", "general.quantization_version", "general.quantized_by",
                 "general.file_type", "split.count", "split.tensors.count",
                 "quantize.imatrix.file", "quantize.imatrix.dataset",
                 "quantize.imatrix.entries_count", "quantize.imatrix.chunks_count"]
    for k in meta_keys:
        if first_meta_kvs and k in first_meta_kvs:
            v = first_meta_kvs[k]
            if isinstance(v, str) and len(v) > 200:
                v = v[:200] + "..."
            meta[k] = v

    doc = {
        "schema": "radiance.gguf-header-types.v1",
        "repo": args.repo,
        "subdir": args.subdir,
        "revision": args.revision if args.repo else None,
        "architecture": arch,
        "gguf_version": format_version,
        "quantized_by": quantized_by,
        "quantization_version": quant_version,
        "alignment": shards[0]["alignment"] if shards else None,
        "metadata": meta,
        "tensor_count": len(all_tensors),
        "split_tensors_count": split_tensors_count,
        "type_counts": dict(sorted(type_counts.items())),
        "layers": layer_summary,
        "tensors": {k: all_tensors[k] for k in sorted(all_tensors)},
        "shards": shards,
        "range_read": {
            "requests": requests,
            "bytes_read": total_read,
            "total_shard_bytes": total_file_bytes,
            "read_fraction": (total_read / total_file_bytes) if total_file_bytes else None,
            "max_bytes_in_one_read": max((x[2] for s in shards for x in s["range_requests"]),
                                         default=0),
        },
        "duplicate_names": duplicate_names,
        "errors": errors,
        "checks": checks,
        "ok": all(checks.values()),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=False)
        f.write("\n")
    print(json.dumps({
        "out": args.out,
        "tensor_count": doc["tensor_count"],
        "type_counts": doc["type_counts"],
        "ok": doc["ok"],
        "checks": checks,
        "bytes_read": total_read,
        "total_shard_bytes": total_file_bytes,
        "read_fraction": doc["range_read"]["read_fraction"],
        "errors": errors[:10],
    }, indent=1))
    if not doc["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
