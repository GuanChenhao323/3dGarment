"""Recover every vote from ordered program JSON, independent of training tokens."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from boundary_bundles import records, target_of
from predict_stitch_program import digest, read
from probe_mate_length import curve

from experiments.structure import fit_local_gather as fit
from sewable.gen.stitch_program import expand


def verify(root, paired, part):
    folder = root / fit.STUDY
    m = fit.check(folder, part)
    bank = read(root / "regional_fit" / part / "done.json")
    pairs = [
        k for k, opts in zip(bank["keys"], bank["vocab"], strict=True) for _ in opts
    ]
    src = paired / "program.train.jsonl"
    if (
        digest(src) != read(paired / "paired.json")["train"]["program"]["sha256"]
        or digest(paired / "paired.json") != read(folder / "protocol.json")["paired"]
    ):
        raise ValueError("Training data changed")
    expected = defaultdict(dict)
    for k, r in read(folder / part / "votes.json").items():
        h, _, side = map(int, k.split("_"))
        key = tuple(pairs[h]), side
        for i, interval in zip(r["ids"], r["intervals"], strict=True):
            if key in expected[i]:
                raise ValueError("Repeated directed pair")
            expected[i][key] = interval
    total = checked = 0
    err = 0.0
    for i, item in enumerate(itertools.islice(records(src), m["n"])):
        obj = json.loads(target_of(item))
        codes = obj.pop("relations")
        ops = expand(obj, codes)
        panels = {p["name"]: p for p in obj["panels"]}
        result = {}
        for op in ops:
            if op[0] != "gather" or op[3] <= 1.1 + 1e-6:
                continue
            _, a, b, r = op
            key = tuple(sorted([a[0], b[0]])), int(a > b)
            length = curve(panels[b[0]], b[1]).length()
            lo, hi = result.get(key, (1.1, 3.0))
            if length > 0:
                allowed = 3 * r / length
                lo, hi = max(lo, r - allowed), min(hi, r + allowed)
            result[key] = lo, hi
            total += 1
        if result.keys() != expected[i].keys():
            raise ValueError("Training addresses changed")
        for k, v in result.items():
            err = max(err, float(np.max(np.abs(np.subtract(v, expected[i][k])))))
            checked += 1
    if total != m["verified"] or checked != m["votes"] or err > 2e-6:
        raise ValueError((total, checked, err))
    print(part, "verified", total, checked, "max error", err)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("paired", type=Path)
    args = p.parse_args()
    for part in ("first", "all"):
        verify(args.root, args.paired, part)
