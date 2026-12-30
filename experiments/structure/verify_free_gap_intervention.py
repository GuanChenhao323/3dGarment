"""Verify S378 transport by reconstructing every target address modulo panel origins."""

import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read

from experiments.structure import free_gap_intervention as gap


def check(tokens, truth, mapping):
    out, skip, over, _ = gap.transform(tokens, truth, mapping, "both")
    if skip or over:
        raise ValueError("Exact replay requires absence of fallbacks")
    a = gap.trainer.rows(tokens)[0]
    b = gap.trainer.rows(out)[0]
    m = {j: mapping[i] for i, j in zip(a, b, strict=True)}
    src, stitches = gap.support.shape(out)
    dst, refs = gap.support.shape(truth)
    if set(m.values()) != {v for x, y, _ in refs for v in (x, y)} or len(m) != len(a):
        raise ValueError("Address drift")
    target = {(frozenset((x, y)), f) for x, y, f in refs}
    if {(frozenset((m[x], m[y])), f) for x, y, f in stitches} != target:
        raise ValueError("Stitch drift")
    moved = rotated = 0
    for i, (k, n) in enumerate(src.items()):
        witness = {(v, (j - t) % n) for (p, t), (v, j) in m.items() if p == k}
        if len(witness) != 1:
            raise ValueError("Missing rigid cyclic shift")
        v, s = witness.pop()
        if dst[v] != n:
            raise ValueError("Panel size drift")
        moved += int(v != list(dst)[i])
        rotated += int(s != 0)
    if out == truth:
        if moved or rotated:
            raise ValueError("Nonunique identity")
        kind = "identical"
    elif moved and rotated:
        kind = "both"
    elif moved:
        kind = "permutation"
    elif rotated:
        kind = "origin"
    else:
        kind = "encoding"
    return kind, moved, rotated


def run(root, data, receipt):
    folder = root / gap.STUDY / "all"
    info = read(folder / "done.json")
    if digest(folder / "done.json") != receipt or any(
        digest(folder / k) != v for k, v in info["files"].items()
    ):
        raise ValueError("Receipt drift")
    plan = root / gap.support.STUDY / "all"
    if (
        digest(plan / "done.json") != gap.trainer.SOURCE
        or digest(plan / "plans.json")
        != read(plan / "done.json")["files"]["plans.json"]
        or digest(data / "shapes.npz") != read(plan.parent / "protocol.json")["data"]
    ):
        raise ValueError("Inputs changed")
    plans = read(plan / "plans.json")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        ids = f["offsets"]
        seq = f["steps"][:, 0]
    groups = {}
    with (folder / "panels.csv").open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    if [int(r["rank"]) for r in rows] != [
        r["rank"] for r in plans if r["status"] == "sewn" and r["whole"]
    ]:
        raise ValueError("Membership drift")
    for r in rows:
        i = int(r["rank"]) - 1
        row = plans[i]
        k, m, t = check(
            row["actions"],
            seq[ids[i] : ids[i + 1]].tolist(),
            {tuple(a): tuple(b) for a, b in row["targets"]},
        )
        diff = float(r["both"]) - float(r["teacher"])
        if k == "identical" and diff != 0:
            raise ValueError("Identical actions yielded different errors")
        groups.setdefault(k, []).append([1, m, t, int(r["ports"]), diff])
    print("type designs reordered_panels shifted_panels ports remaining_total_um")
    for k, values in sorted(groups.items()):
        a, b, c, d, e = map(sum, zip(*values, strict=True))
        print(k, a, b, c, d, round(1000 * e))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("receipt")
    run(**vars(p.parse_args()))
