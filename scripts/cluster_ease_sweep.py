"""Resample complete target-graph clusters and reselect the best measured cutoff in every draw."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from sweep_ease_minimum import GRID


def group_effect(ids, values):
    bins = defaultdict(list)
    for name, v in zip(ids, values, strict=True):
        bins[json.dumps(name, sort_keys=True)].append(v)
    groups = np.array([np.sum(x, axis=0) for x in bins.values()])
    sizes = np.array(list(map(len, bins.values())))
    totals = groups.sum(0)
    best = int(np.argmax(totals[1:]))
    delta = groups[:, 0] - groups[:, best + 1]
    leave = totals - groups
    # The comparator may choose the best threshold again after dropping a graph.
    gap = leave[:, 0] - leave[:, 1:].max(1)
    rng = np.random.default_rng(1212)
    replicate = []
    for _ in range(100):
        idx = rng.integers(len(groups), size=(100, len(groups)))
        scores = groups[idx].sum(axis=1)
        replicate.extend((scores[:, 0] - scores[:, 1:].max(axis=1)) / sizes[idx].sum(1))
    lo, hi = np.rint(np.percentile(replicate, [2.5, 97.5]) * 1e6).astype(int)
    return {
        "n": int(sizes.sum()),
        "groups": len(groups),
        "largest": max(sizes),
        "program": totals[0],
        "minimum": best,
        "measured": totals[1 + best],
        "gap": delta.sum(),
        "positive": int((delta > 0).sum()),
        "negative": int((delta < 0).sum()),
        "top_gain": delta.max(),
        "worst_leave_one_gap": gap.min(),
        "low_ppm": lo,
        "high_ppm": hi,
    }


def audit(source, support):
    _, sh = inputs(source, "all", "sweep_ease_minimum")
    _, nh = inputs(support, "all", "audit_closure_support")
    arr = []
    for i in range(1, 501):
        r = checked(source, sh, i)
        n = checked(support, nh, i)
        if r["input"][3:5] != n["input"][1:3]:
            raise ValueError("Different action archives")
        arr.append((r, n))
    result = []
    for scope in ("design", "exact", "runs"):
        ids = [r["rank"] if scope == "design" else n[scope]["target"] for r, n in arr]
        for metric in ("joint", "joint_exact", "amount", "ease_three"):
            values = np.array(
                [
                    [r["stats"][m][metric] for m in ("program", *map(str, GRID))]
                    for r, _ in arr
                ]
            )
            result.append(
                {"scope": scope, "metric": metric, **group_effect(ids, values)}
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("support", type=Path)
    table = audit(**vars(p.parse_args()))
    w = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(table)
