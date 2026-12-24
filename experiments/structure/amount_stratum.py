"""Localize the gain from supplied ratios without changing any predicted gather site."""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

from experiments.structure import verify_pair_magnitude as audit

src = audit.src
old = audit.old
ARCHIVE = "a49f29b2619239f712c65a3c4a8eb7c0c034a9deb20fee12c7512f7e6fe9ad64"
FIELDS = ("cut_ok", "length_ok", "located", "combined")


def side(r):
    return (r > 1) - (r < 1)


def consistent(code, r, a, b):
    p = audit.predicted_ratio(code)
    if side(p) != side(r):
        raise ValueError("Requires a different site or donor")
    n = math.hypot(*a)
    if not abs(math.hypot(*b) - n) <= 2e-5 + 2e-6 * n:
        raise ValueError("Rescaled seam")
    for values, k in ((a, p), (b, r)):
        expected = n / math.hypot(1, k)
        for z, w in zip(values, (k * expected, expected), strict=True):
            if not abs(z - w) <= 2e-5 + 2e-6 * w:
                raise ValueError("Unexpected allocation")


def arm(row, k):
    entries = row["entries"]
    return entries[entries[k].get("owner", k)]


def verify(row, raw, loc, ref):
    chosen = raw["drawings"][raw["owners"]["joint"]]
    original = arm(row, "predicted")
    target = arm(row, "direction")
    stitches = chosen["free"]["drawing"]["geometry"]["stitches"]
    for e in (original, target):
        d = e["drawing"]
        if d["status"] != "ok" or d["geometry"]["stitches"] != stitches:
            raise ValueError("Topology changed")
    m = {tuple(a): tuple(b) for a, b in loc["addresses"]}
    _, decl = audit.reference(ref)
    for (a, b, _), code, x, y in zip(
        stitches,
        chosen["entries"]["separate"]["rules"],
        original["goal"],
        target["goal"],
        strict=True,
    ):
        u, v = m[tuple(a)], m[tuple(b)]
        r = audit.target_ratio(decl.seam_relation_for_stitch(u, v), u, v)
        consistent(code, r, x, y)


def counts(rows):
    out = []
    for g, n, correct in (
        ("all", 500, 212),
        ("separated", 296, 70),
        ("unseen", 111, None),
        ("novel", 42, None),
    ):
        part = [r for r in rows if g == "all" or r[g]]
        if len(part) != n or (
            correct is not None and sum(r["directed"] for r in part) != correct
        ):
            raise ValueError("Group drift")
        baseline = np.array(
            [[r["scores"]["predicted"][k] for k in FIELDS] for r in part]
        )
        direction = np.array(
            [[r["scores"]["direction"][k] for k in FIELDS] for r in part]
        )
        keep = np.array([r["directed"] for r in part], dtype=bool)[:, None]
        step = (direction - baseline) * keep
        residual = (direction - baseline) * (~keep)
        for name, delta in (("amount", step), ("remaining", residual)):
            by_image = src.prior.interval(delta)
            by_order = src.prior.cluster([r["key"] for r in part], delta.tolist())
            for j, k in enumerate(FIELDS):
                a = baseline[:, j]
                b = direction[:, j]
                d = delta[:, j]
                if name == "amount":
                    left, right = a, a + d
                else:
                    left, right = b - d, b
                gain, loss = int((d > 0).sum()), int((d < 0).sum())
                ppm, lo, hi = by_image[j]
                z = by_order[j]
                if (
                    z["delta_ppm"] != ppm
                    or int(right.sum() - left.sum()) != gain - loss
                ):
                    raise ValueError("Unpaired")
                out.append(
                    {
                        "group": g,
                        "step": name,
                        "metric": k,
                        "n": n,
                        "directed": int(keep.sum()),
                        "before": int(left.sum()),
                        "after": int(right.sum()),
                        "gain": gain,
                        "loss": loss,
                        "already_located": int(baseline[d > 0, 2].sum()),
                        "delta_ppm": int(ppm),
                        "lo": int(lo),
                        "hi": int(hi),
                        "orders": z["groups"],
                        "cluster_lo": z["lo_ppm"],
                        "cluster_hi": z["hi_ppm"],
                    }
                )
    return out


def run(root, paired, refs):
    folder = root / src.STUDY
    tag = old.read(folder / "protocol.json")
    idx = old.bind(folder, ARCHIVE)
    if (
        tag["paired"] != old.digest(paired / "paired.json")
        or tag["refs"] != old.digest(refs)
        or tag["archives"] != src.ARCHIVES
    ):
        raise ValueError("Input changes")
    parents = [(root / k, old.bind(root / k, h)) for k, h in src.ARCHIVES.items()]
    cohort = old.cohort(paired, refs)
    rows = []
    for i in range(1, 501):
        row = old.checked(folder, idx, i)
        if row["input"] != [f[f"case_{i:03d}.json"] for _, f in parents]:
            raise ValueError("Wrong parent")
        sep = old.checked(*parents[3], i)
        row["directed"] = sep["sides"]
        if row["directed"]:
            if not row["eligible"]:
                raise ValueError("Missing map")
            verify(
                row,
                old.checked(*parents[1], i),
                old.checked(*parents[2], i),
                cohort[i - 1],
            )
        rows.append(row)
        if i == 8:
            print("Pilot checked", file=sys.stderr, flush=True)
    table = counts(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
