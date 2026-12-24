"""Cross the two paired effects and resample signed target structures."""

import argparse
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model

SPEC = Path("docs/route-clusters.md")
STUDY = "route_clusters"
ARCHIVES = {
    "grade_blind_radius": "7c56e10f23244259e43d039e6ed9447cdc937ba3557c29544c2abe20c57f82c9",
    "grade_cut_route": "c59637a51cb8b408c3fefc972060d5e79315f60bba8f6984555efd1be8fcab84",
}
PAIRS = (
    ("late", "equal10"),
    ("wide", "equalwide"),
    ("early", "wide"),
    ("pre_early", "pre_late"),
    ("post_early", "post_wide"),
)
METRICS = ("signed_verified", "signed_joint", "t1_fail")
ORDER = [(a, b, k) for a, b in PAIRS for k in METRICS]


def evaluate(items, sig):
    fixed, routed = items
    if routed["input"][2] != sig[0]:
        raise ValueError("Mismatched grading input")
    src = fixed["scores"]
    for name in ("early", "late", "wide"):
        if any(src[name][k] != routed["scores"][name][k] for k in METRICS):
            raise ValueError("Changed outcome")
    scores = {**routed["scores"], **src}
    delta = [scores[a][k] - scores[b][k] for a, b, k in ORDER]
    if not all(x in (-1, 0, 1) for x in delta):
        raise ValueError("Need binary outcomes")
    return {"contour": routed["contour"], "delta": delta}


def overlap(x, y):
    if len(x) != len(y) or not set(x).union(y) <= {-1, 0, 1}:
        raise ValueError("Unpaired changes")
    return [
        {
            "small": i,
            "wide": j,
            "designs": sum(a == i and b == j for a, b in zip(x, y, strict=True)),
        }
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
    ]


def stable(row):
    return int(row["lo_ppm"] > 0 and row["leave_min"] > 0)


def tables(rows):
    tags = [r["contour"] for r in rows]
    if len(rows) != 500 or len(set(tags)) != 325:
        raise ValueError("Changed structures")
    delta = np.array([r["delta"] for r in rows], dtype=int)
    data = []
    for (a, b, k), v in zip(ORDER, cluster(tags, delta), strict=True):
        data.append({"a": a, "b": b, "metric": k, **v})
    cross = []
    for f in METRICS:
        x, y = (delta[:, ORDER.index((a, b, f))].tolist() for a, b in PAIRS[:2])
        if f == "signed_verified" and any(
            t.count(1) != 22 or t.count(-1) != 1 for t in (x, y)
        ):
            raise ValueError("Signed effect changed")
        cross.extend({"metric": f, **z} for z in overlap(x, y))
    checks = [
        stable(z)
        for z in data
        if z["metric"] == "signed_verified" and (z["a"], z["b"]) in PAIRS[:2]
    ]
    if len(checks) != 2:
        raise ValueError("Primary contrasts missing")
    return {
        "route_clusters.csv": data,
        "route_overlap.csv": cross,
        "route_stability.csv": [
            {"small": checks[0], "wide": checks[1], "both": int(all(checks))}
        ],
    }


def run(root, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "helpers": model.signature(("cluster_plan_rules", "stitch_topology")),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(d, f, i) for d, f in arc]
            rows.append({"rank": i, "input": sig, **evaluate(items, sig)})
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
