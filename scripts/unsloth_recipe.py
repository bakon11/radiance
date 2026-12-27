#!/usr/bin/env python3
"""Turn a GGUF header type map (gguf_header_types.py) into a rad-convert recipe.

Maps each Unsloth GGUF tensor's GGML quant type to the Radiance recipe rule for its
logical weight and layer: direct `ggml type=...` where Radiance's libquant and its
GGUF-block kernels both support the type, `cast dtype=...` for float tensors, and a
documented nearest-supported fallback where the GPU kernels cannot read Unsloth's type.

The mapping is by tensor-name shape, not by model name or layer count. Layers/stages
the GGUF does not carry (e.g. MTP/DSpark) are copied from --base-recipe unchanged.
"""
import argparse
import collections
import json
import re

# Nominal bits per weight for the GGML block types (block bytes / block values * 8).
GGML_BITS = {
    "q4_0": 18 / 32 * 8, "q4_1": 20 / 32 * 8, "q5_0": 22 / 32 * 8, "q5_1": 24 / 32 * 8,
    "q8_0": 34 / 32 * 8, "q2_K": 84 / 256 * 8, "q3_K": 110 / 256 * 8,
    "q4_K": 144 / 256 * 8, "q5_K": 176 / 256 * 8, "q6_K": 210 / 256 * 8,
    "iq4_nl": 18 / 32 * 8, "iq4_xs": 136 / 256 * 8, "iq2_xxs": 66 / 256 * 8,
    "iq2_xs": 74 / 256 * 8, "iq2_s": 82 / 256 * 8, "iq3_xxs": 98 / 256 * 8,
    "iq3_s": 110 / 256 * 8, "iq1_s": 50 / 256 * 8, "iq1_m": 56 / 256 * 8,
    "mxfp4": 17 / 32 * 8, "nvfp4": 36 / 64 * 8,
}

# Types Radiance's GGUF-block kernels (libr4d/r4d_ds41_ggml and its shape table) read.
KERNEL_SUPPORTED = {"q8_0", "q5_K", "q6_K", "iq4_nl", "iq2_xxs", "iq1_s", "iq3_xxs"}

# Types the Engram per-layer token table reader accepts in place (single-level affine
# or bf16): codes + one scale per group + optional codebook.
TABLE_SUPPORTED = {"q8_0", "q4_0", "iq4_nl", "bf16", "f32"}
TABLE_FALLBACK = "iq4_nl"

FLOAT_MAP = {"f32": "f32", "bf16": "bf16", "f16": "f16"}


def nearest_supported(t):
    """Nearest kernel-supported ggml type by nominal bits per weight; ties go up."""
    if t in KERNEL_SUPPORTED:
        return t
    b = GGML_BITS[t]
    best = None
    for s in sorted(KERNEL_SUPPORTED):
        if s not in GGML_BITS:
            continue
        d = abs(GGML_BITS[s] - b)
        up = GGML_BITS[s] >= b
        key = (round(d, 6), 0 if up else 1, s)
        if best is None or key < best[0]:
            best = (key, s)
    return best[1]


def type_rule(t, name, fallbacks):
    if t in FLOAT_MAP:
        return "cast", "dtype=" + FLOAT_MAP[t]
    if t not in GGML_BITS:
        raise SystemExit("unknown GGUF type %r on %s" % (t, name))
    if name.endswith(".per_layer_token_embd.weight") or name == "per_layer_token_embd.weight":
        if t not in TABLE_SUPPORTED:
            fb = TABLE_FALLBACK
            fallbacks[(t, "engram-table")] = fb
            return "ggml", "type=" + fb
    if t in KERNEL_SUPPORTED:
        return "ggml", "type=" + t
    fb = nearest_supported(t)
    fallbacks[(t, "ggml-kernel")] = fb
    return "ggml", "type=" + fb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", required=True, help="JSON from gguf_header_types.py")
    ap.add_argument("--base-recipe", required=True, help="recipe with stages the GGUF lacks")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    doc = json.load(open(args.types))
    tensors = doc["tensors"]
    fallbacks = {}
    rules = {}          # logical pattern -> (quantizer, options)
    used = set()
    warnings = []

    def logical(name):
        m = re.match(r"blk\.(\d+)\.(.+)$", name)
        if not m:
            return name, None, None
        return None, int(m.group(1)), m.group(2)

    def set_rule(pattern, rule, src_names):
        if pattern in rules and rules[pattern] != rule:
            raise SystemExit("conflicting rules for %s from %s: %r vs %r" %
                             (pattern, src_names, rules[pattern], rule))
        rules[pattern] = rule
        used.update(src_names)

    def rule_for(name):
        return type_rule(tensors[name]["type"], name, fallbacks)

    layer_re = re.compile(r"blk\.(\d+)\.")
    layers = set()
    for name in tensors:
        m = layer_re.match(name)
        if m:
            layers.add(int(m.group(1)))

    # Non-layer model weights.
    for name in ["token_embd.weight", "output.weight", "output_norm.weight",
                 "per_layer_token_embd.weight"]:
        if name in tensors:
            set_rule(name, rule_for(name), [name])

    # Per-layer weights.  Reduce the GGUF's split projections to Radiance's logical names.
    for l in sorted(layers):
        p = "blk.%d." % l
        # Projections Radiance joins or splits.
        if p + "attn_output_a.weight" in tensors:
            r = rule_for(p + "attn_output_a.weight")
            for g in range(8):
                set_rule(p + "attn_output_a.g%d.weight" % g, r, [p + "attn_output_a.weight"])
        if p + "attn_compressor_kv.weight" in tensors:
            kv = p + "attn_compressor_kv.weight"
            gate = p + "attn_compressor_gate.weight"
            rkv = rule_for(kv)
            if gate in tensors:
                rg = rule_for(gate)
                if rg != rkv:
                    warnings.append("compressor kv/gate types differ at layer %d" % l)
                set_rule(p + "attn_compressor_kvg.weight", rkv, [kv, gate])
            else:
                set_rule(p + "attn_compressor_kv.weight", rkv, [kv])
        if p + "ffn_gate_shexp.weight" in tensors and p + "ffn_up_shexp.weight" in tensors:
            g, u = p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"
            rg, ru = rule_for(g), rule_for(u)
            if rg != ru:
                warnings.append("shared gate/up types differ at layer %d" % l)
            set_rule(p + "ffn_gate_up_shexp.weight", rg, [g, u])
        if p + "ffn_gate_exps.weight" in tensors and p + "ffn_up_exps.weight" in tensors:
            g, u = p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight"
            rg, ru = rule_for(g), rule_for(u)
            if rg != ru:
                warnings.append("expert gate/up types differ at layer %d" % l)
            set_rule(p + "ffn_gate_up_exps.*.weight", rg, [g, u])
        if p + "ffn_down_exps.weight" in tensors:
            d = p + "ffn_down_exps.weight"
            set_rule(p + "ffn_down_exps.*.weight", rule_for(d), [d])
        if p + "ffn_gate_inp.weight" in tensors:
            n = p + "ffn_gate_inp.weight"
            set_rule(p + "glm_router.weight", rule_for(n), [n])
        if p + "exp_probs_b.bias" in tensors:
            n = p + "exp_probs_b.bias"
            set_rule(p + "glm_router.correction", rule_for(n), [n])
        if p + "exp_probs_b_vl.bias" in tensors:
            n = p + "exp_probs_b_vl.bias"
            set_rule(p + "glm_router.correction_vl", rule_for(n), [n])

    # Direct-name tensors (attention, norms, router params, indexer, Engram, hc_*).
    for name in sorted(tensors):
        if name in used:
            continue
        ln, layer, rest = logical(name)
        if layer is None:
            continue
        # Skip the pieces already consumed above.
        if rest in ("attn_output_a.weight", "attn_compressor_kv.weight",
                    "attn_compressor_gate.weight", "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                    "ffn_down_exps.weight", "ffn_gate_inp.weight", "exp_probs_b.bias",
                    "exp_probs_b_vl.bias"):
            continue
        set_rule(name, rule_for(name), [name])

    # Base-recipe rules for layers/stages absent from the GGUF (MTP stages, dspark.*).
    base_rules = []
    for line in open(args.base_recipe):
        w = line.split("#", 1)[0].split()
        if not w:
            continue
        pat = w[0]
        m = layer_re.match(pat)
        if m and int(m.group(1)) not in layers:
            base_rules.append(w)
        elif pat.startswith("dspark."):
            base_rules.append(w)

    # Order: non-layer, then layer ascending, then base-rule stages.
    def order_key(pat):
        if pat.startswith("dspark."):
            return (3, 0, pat)
        m = layer_re.match(pat)
        if m:
            return (1, int(m.group(1)), pat)
        return (0, 0, pat)

    lines = []
    lines.append("# DeepSeek-V4.1-Flash-1214 dynamic allocation copied from Unsloth "
                 "%s (%s)." % (args.types.rsplit("/", 1)[-1], doc.get("subdir") or ""))
    lines.append("# Generated by scripts/unsloth_recipe.py from the GGUF header type map; "
                 "first match wins.")
    lines.append("# Unsloth types not read by Radiance's GGUF-block kernels are mapped to the "
                 "nearest supported type:")
    for (t, why), fb in sorted(fallbacks.items()):
        lines.append("#   %s -> %s (%s; nominal %.3f -> %.3f bits/weight)" %
                     (t, fb, why, GGML_BITS[t], GGML_BITS[fb]))
    lines.append("# The Engram per-layer table carries q5_K in the GGUF; its reader accepts "
                 "single-level affine tables only -> iq4_nl.")
    lines.append("# Layers/stages absent from the GGUF (MTP blk.40-42, dspark.*) are copied "
                 "from the base recipe.")
    lines.append("# PATTERN  QUANTISER  OPTIONS")
    for pat in sorted(rules, key=order_key):
        q, opt = rules[pat]
        lines.append("%s  %s  %s" % (pat, q, opt))
    for w in base_rules:
        lines.append(" ".join(w))
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")

    stats = collections.Counter(rules[p] for p in rules)
    print(json.dumps({
        "out": args.out,
        "gguf_tensors": len(tensors),
        "mapped_tensors": len(used),
        "unmapped_tensors": sorted(set(tensors) - used),
        "rules": len(rules),
        "base_rules": len(base_rules),
        "fallbacks": {"%s (%s)" % k: v for k, v in sorted(fallbacks.items())},
        "warnings": warnings,
        "rule_counts": {"%s %s" % k: v for k, v in sorted(stats.items())},
    }, indent=1))
    if set(tensors) - used:
        raise SystemExit("some GGUF tensors were not mapped")


if __name__ == "__main__":
    main()
