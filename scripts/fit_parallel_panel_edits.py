"""Learn straight four-sided panel topologies whose opposite edge vectors cancel."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from panel_shape_prior import topology
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id


def closure(panel):
    if (
        len(panel["verts"]) != 4
        or len(panel["edges"]) != 4
        or any(e[0] != "line" for e in panel["edges"])
    ):
        return None
    endpoints = np.array(panel.get("ep", [(i, (i + 1) % 4) for i in range(4)]))
    if not np.array_equal(endpoints[:, 1], np.roll(endpoints[:, 0], -1)):
        return None
    xy = np.array(panel["verts"])
    vectors = xy[endpoints[:, 1]] - xy[endpoints[:, 0]]
    return float(np.max(np.linalg.norm(vectors[:2] + vectors[2:], axis=1)))


def run(a):
    independent = set(json.loads(a.holdout.read_text())["ids"])
    valid = by_id(a.valid)
    selected = {r["id"] for r in list(valid.values())[:500]} | independent
    forbidden = {valid[k]["design_id"] for k in selected}
    if len(forbidden) != 1000:
        raise ValueError("Overlapping validation designs")
    stats = defaultdict(Counter)
    seen = set()
    with a.train.open() as f:
        for r in map(json.loads, islice(f, 16000)):
            if (
                r["split"] != "train"
                or r["design_id"] in forbidden
                or r["meta"].get("perturb_geometry")
            ):
                raise ValueError("Invalid or overlapping training design")
            if "__default_body__" not in r["id"] or r["design_id"] in seen:
                continue
            seen.add(r["design_id"])
            for p in json.loads(r["geometry_text"])["panels"]:
                gap = closure(p)
                if gap is not None:
                    s = stats[topology(p)]
                    s["samples"] += 1
                    s["within_1mm"] += int(gap <= 1)
    supported = {
        k
        for k, v in stats.items()
        if v["samples"] >= 50 and v["samples"] == v["within_1mm"]
    }
    if not supported:
        raise ValueError("No supported regular panels")
    checks = defaultdict(Counter)
    for gid in selected:
        cohort = "holdout" if gid in independent else "original"
        for p in json.loads(valid[gid]["geometry_text"])["panels"]:
            if topology(p) in supported:
                gap = closure(p)
                if gap is None:
                    raise ValueError("Invalid supported topology")
                s = checks[cohort]
                s["panels"] += 1
                s["within_1mm"] += int(gap <= 1)
    record_json(
        a.out,
        {
            "training_designs": len(seen),
            "supported": sorted(supported),
            "stats": dict(stats),
            "validation": dict(checks),
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("train", "valid", "holdout", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    run(ap.parse_args())
