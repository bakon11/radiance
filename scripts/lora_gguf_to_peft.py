#!/usr/bin/env python3
"""lora_gguf_to_peft.py -- convert a GGUF LoRA adapter into a PEFT safetensors file.

Radiance's `rad-convert --lora` reads PEFT safetensors: `<module>.lora_A.weight` [r, K],
`<module>.lora_B.weight` [N, r] and optional `<module>.alpha`. A GGUF LoRA (llama.cpp's
`convert_lora_to_gguf.py` output) spells each pair `<base>.lora_a` / `<base>.lora_b` with
ggml's fastest-first dims, so 2-D pairs are transposed relative to PEFT and a routed-expert
pair is one 3-D stacked tensor whose leading expert axis has to be split into one pair per
target. This tool does that conversion and nothing model-specific: the GGUF name -> target
tensor name mapping is supplied by `--map`.

Map JSON:
    {"rules": [
        {"match": "blk.*.attn_output_b.weight",
         "target": "layers.*.attn.wo_b.weight"},
        {"match": "blk.*.ffn_down_exps.weight",
         "target": "layers.*.ffn.experts.{e}.w2.weight"}
    ]}

`match` and `target` each hold at most one `*`; the run matched by `*` is substituted into
the target. A 3-D GGUF pair additionally expands over its expert axis `E`; `{e}` in the
target is replaced by 0..E-1. A 2-D pair requires a target without `{e}`, and a 3-D pair
requires one with it. Targets are checkpoint tensor names: the trailing `.weight` is
stripped to form the PEFT module name.

With `--index model.safetensors.index.json`, every target is checked against the checkpoint
tensor it names: it must exist, its rows must equal B's rows N, and its stored width must be
either K or (for packed I8 codes) K/2. No tensor data is read beyond safetensors headers.

usage: scripts/lora_gguf_to_peft.py LORA.gguf -o adapter.safetensors --map map.json \
           [--index model.safetensors.index.json]
"""
import argparse
import json
import os
import struct
import sys

GGUF_MAGIC = b"GGUF"
GGUF_TYPES = {
    0: ("u8", 1, "<B"), 1: ("i8", 1, "<b"), 2: ("u16", 2, "<H"),
    3: ("i16", 2, "<h"), 4: ("u32", 4, "<I"), 5: ("i32", 4, "<i"),
    6: ("f32", 4, "<f"), 7: ("bool", 1, "<?"), 8: ("str", None, None),
    9: ("arr", None, None), 10: ("u64", 8, "<Q"), 11: ("i64", 8, "<q"),
    12: ("f64", 8, "<d"),
}
# ggml tensor types this reads; the output keeps the same element representation.
GGML_DTYPES = {
    0: ("F32", 4),
    1: ("F16", 2),
    30: ("BF16", 2),
}


class GgufReader:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self._read_header()

    def close(self):
        self.f.close()

    def _read_str(self):
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n).decode("utf-8")

    def _read_value(self, typ):
        if typ == 8:
            return self._read_str()
        if typ == 9:
            elem = struct.unpack("<I", self.f.read(4))[0]
            n = struct.unpack("<Q", self.f.read(8))[0]
            return [self._read_value(elem) for _ in range(n)]
        if typ not in GGUF_TYPES:
            raise ValueError(f"unknown GGUF metadata type {typ}")
        _, _, fmt = GGUF_TYPES[typ]
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def _read_header(self):
        if self.f.read(4) != GGUF_MAGIC:
            raise ValueError(f"{self.path}: not a GGUF file")
        version = struct.unpack("<I", self.f.read(4))[0]
        if version not in (2, 3):
            raise ValueError(f"{self.path}: GGUF version {version} is not supported")
        n_tensors, n_kv = struct.unpack("<QQ", self.f.read(16))
        self.kv = {}
        self.alignment = 32
        for _ in range(n_kv):
            key = self._read_str()
            typ = struct.unpack("<I", self.f.read(4))[0]
            val = self._read_value(typ)
            self.kv[key] = val
            if key == "general.alignment":
                self.alignment = int(val)
        if self.alignment <= 0 or self.alignment & (self.alignment - 1):
            raise ValueError(f"{self.path}: alignment {self.alignment} is not a power of two")
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._read_str()
            ndim = struct.unpack("<I", self.f.read(4))[0]
            dims = list(struct.unpack("<" + "Q" * ndim, self.f.read(8 * ndim)))
            dtype = struct.unpack("<I", self.f.read(4))[0]
            offset = struct.unpack("<Q", self.f.read(8))[0]
            self.tensors[name] = {"dims": dims, "dtype": dtype, "offset": offset}
        pos = self.f.tell()
        self.data_start = (pos + self.alignment - 1) // self.alignment * self.alignment

    def raw(self, name):
        t = self.tensors[name]
        if t["dtype"] not in GGML_DTYPES:
            raise ValueError(f"{self.path}: tensor {name} has unsupported ggml dtype {t['dtype']}")
        label, esize = GGML_DTYPES[t["dtype"]]
        nelem = 1
        for d in t["dims"]:
            nelem *= d
        self.f.seek(self.data_start + t["offset"])
        data = self.f.read(nelem * esize)
        if len(data) != nelem * esize:
            raise ValueError(f"{self.path}: tensor {name} is truncated")
        return label, list(reversed(t["dims"])), data


def load_map(path):
    j = json.load(open(path))
    rules = []
    for r in j.get("rules", []):
        match = r.get("match")
        target = r.get("target")
        if not isinstance(match, str) or not isinstance(target, str):
            raise ValueError(f"{path}: each rule needs string match and target")
        if match.count("*") > 1 or target.count("*") > 1:
            raise ValueError(f"{path}: rule {match!r} has more than one '*'")
        rules.append((match, target))
    if not rules:
        raise ValueError(f"{path}: no rules")
    return rules


def apply_map(base, rules):
    for match, target in rules:
        if "*" in match:
            pre, suf = match.split("*", 1)
            if not (base.startswith(pre) and base.endswith(suf)):
                continue
            tok = base[len(pre):len(base) - len(suf) if suf else None]
            if not tok:
                continue
        else:
            if base != match:
                continue
            tok = ""
        if "*" in target:
            pre, suf = target.split("*", 1)
            return pre + tok + suf
        return target
    raise ValueError(f"no map rule matches {base!r}")


def slice_expert(tensor, label, shape, data, e):
    esize = 4 if label == "F32" else 2
    stride = 1
    for d in shape[1:]:
        stride *= d
    start = e * stride * esize
    return shape[1:], data[start:start + stride * esize]


def read_safetensors_headers(index_path):
    idx = json.load(open(index_path))
    weight_map = idx.get("weight_map", {})
    base = os.path.dirname(os.path.abspath(index_path))
    headers = {}
    for tensor, shard in weight_map.items():
        if shard not in headers:
            p = os.path.join(base, shard)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                headers[shard] = json.loads(f.read(n))
    out = {}
    for tensor, shard in weight_map.items():
        meta = headers[shard].get(tensor)
        if meta is not None:
            out[tensor] = (meta.get("dtype"), meta.get("shape"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="GGUF LoRA file")
    ap.add_argument("-o", "--out", required=True, help="output PEFT .safetensors")
    ap.add_argument("--map", required=True, help="GGUF module -> checkpoint tensor map JSON")
    ap.add_argument("--index", default="", help="optional model.safetensors.index.json to verify targets")
    a = ap.parse_args()

    rules = load_map(a.map)
    index = read_safetensors_headers(a.index) if a.index else None
    g = GgufReader(a.input)
    try:
        alpha = float(g.kv.get("adapter.lora_alpha", 1.0))
        pairs = {}
        for name, t in g.tensors.items():
            if name.endswith(".lora_a"):
                kind, base = "A", name[:-7]
            elif name.endswith(".lora_b"):
                kind, base = "B", name[:-7]
            else:
                raise ValueError(f"{a.input}: unexpected tensor {name!r} (not .lora_a/.lora_b)")
            pair = pairs.setdefault(base, {})
            if kind in pair:
                raise ValueError(f"{a.input}: duplicate {kind} for {base}")
            pair[kind] = t
        out = []          # (name, dtype, shape, bytes)
        seen_modules = set()
        modules = 0
        expert_stacks = 0
        for base in sorted(pairs):
            pair = pairs[base]
            if "A" not in pair or "B" not in pair:
                raise ValueError(f"{a.input}: {base} lacks a lora_A or lora_B tensor")
            la, sha, da = g.raw(base + ".lora_a")
            lb, shb, db = g.raw(base + ".lora_b")
            if len(sha) not in (2, 3) or len(shb) not in (2, 3) or len(sha) != len(shb):
                raise ValueError(f"{a.input}: {base} A/B ranks differ or are not 2-D/3-D")
            if la != lb:
                raise ValueError(f"{a.input}: {base} A/B dtypes differ ({la} vs {lb})")
            target = apply_map(base, rules)
            r = sha[-2]
            k = sha[-1]
            n = shb[-2]
            if shb[-1] != r:
                raise ValueError(f"{a.input}: {base} A rank {r} != B rank {shb[-1]}")
            if len(sha) == 2:
                if "{e}" in target:
                    raise ValueError(f"{a.input}: {base} is 2-D but target {target!r} asks for experts")
                mod = target[:-7] if target.endswith(".weight") else target
                if mod in seen_modules:
                    raise ValueError(f"{a.input}: two pairs map to module {mod!r}")
                seen_modules.add(mod)
                modules += 1
                if index is not None:
                    if target not in index:
                        raise ValueError(f"{a.index}: target tensor {target!r} is absent")
                    dt, shp = index[target]
                    if len(shp) != 2 or shp[0] != n or not (shp[1] == k or (dt == "I8" and shp[1] * 2 == k)):
                        raise ValueError(f"{target}: stored {dt} {shp} does not fit N={n} K={k}")
                out.append((mod + ".lora_A.weight", la, [r, k], da))
                out.append((mod + ".lora_B.weight", lb, [n, r], db))
                out.append((mod + ".alpha", "F32", [1], struct.pack("<f", alpha)))
            else:
                if "{e}" not in target:
                    raise ValueError(f"{a.input}: {base} is 3-D but target {target!r} has no {{e}}")
                E = sha[0]
                if shb[0] != E:
                    raise ValueError(f"{a.input}: {base} A/B expert counts differ ({E} vs {shb[0]})")
                expert_stacks += 1
                for e in range(E):
                    tgt = target.replace("{e}", str(e))
                    mod = tgt[:-7] if tgt.endswith(".weight") else tgt
                    if mod in seen_modules:
                        raise ValueError(f"{a.input}: two pairs map to module {mod!r}")
                    seen_modules.add(mod)
                    modules += 1
                    sa, ba = slice_expert("", la, sha, da, e)
                    sb, bb = slice_expert("", lb, shb, db, e)
                    if index is not None:
                        if tgt not in index:
                            raise ValueError(f"{a.index}: target tensor {tgt!r} is absent")
                        dt, shp = index[tgt]
                        if len(shp) != 2 or shp[0] != n or not (shp[1] == k or (dt == "I8" and shp[1] * 2 == k)):
                            raise ValueError(f"{tgt}: stored {dt} {shp} does not fit N={n} K={k}")
                    out.append((mod + ".lora_A.weight", la, sa, ba))
                    out.append((mod + ".lora_B.weight", lb, sb, bb))
                    out.append((mod + ".alpha", "F32", [1], struct.pack("<f", alpha)))
        if not out:
            raise ValueError(f"{a.input}: no LoRA pairs found")
        out.sort(key=lambda t: t[0])
        header = {}
        off = 0
        for name, dt, shape, data in out:
            header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
            off += len(data)
        hb = json.dumps(header, separators=(",", ":")).encode()
        tmp = a.out + ".tmp"
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for _, _, _, data in out:
                f.write(data)
        os.replace(tmp, a.out)
        print(json.dumps({
            "input": a.input, "out": a.out, "modules": modules, "tensors": len(out),
            "bytes": os.path.getsize(a.out), "alpha": alpha, "rank": r,
            "expert_stacks": expert_stacks,
        }, separators=(",", ":")))
    finally:
        g.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"lora_gguf_to_peft: {e}", file=sys.stderr)
        sys.exit(1)
