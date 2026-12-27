#!/usr/bin/env python3
"""Compare the raw outputs two native_bench builds wrote with --dump, value by value.

    python3 tools/native-bench/compare_outputs.py REFERENCE_DIR OTHER_DIR [--json]

Float outputs are compared as float32: how many values differ, the largest absolute and relative difference,
and a PSNR over the reference's range. Index outputs (*_ids.bin) must match exactly. Standard library only.
"""
import argparse
import json
import math
import struct
import sys
from pathlib import Path


def floats(path):
    data = path.read_bytes()
    return struct.unpack(f"<{len(data) // 4}f", data[: len(data) // 4 * 4])


def compare(a_path, b_path):
    if not b_path.exists():
        return {"missing": True}
    if a_path.name.endswith("_ids.bin"):
        same = a_path.read_bytes() == b_path.read_bytes()
        return {"kind": "indices", "identical": same}
    a, b = floats(a_path), floats(b_path)
    if len(a) != len(b):
        return {"kind": "floats", "identical": False, "length": [len(a), len(b)]}
    differ, worst, worst_rel, sq = 0, 0.0, 0.0, 0.0
    lo, hi = math.inf, -math.inf
    for x, y in zip(a, b):
        if math.isfinite(x):
            lo, hi = min(lo, x), max(hi, x)
        if x != y and not (math.isnan(x) and math.isnan(y)):
            differ += 1
            d = abs(x - y)
            worst = max(worst, d)
            worst_rel = max(worst_rel, d / max(abs(x), 1e-12))
            sq += d * d
    span = hi - lo if hi > lo else 1.0
    mse = sq / len(a) if a else 0.0
    return {"kind": "floats", "values": len(a), "identical": differ == 0, "differing": differ,
            "max_abs": worst, "max_rel": worst_rel, "range": span,
            "psnr_db": None if mse == 0 else round(10 * math.log10(span * span / mse), 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("other", type=Path)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    out = {f.stem: compare(f, a.other / f.name) for f in sorted(a.reference.glob("*.bin"))}
    if a.json:
        print(json.dumps(out))
    else:
        for name, r in out.items():
            print(name, r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
