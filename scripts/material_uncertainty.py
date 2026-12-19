"""Paired contour sensitivity and role accuracy for sealed material choices."""

import argparse
import base64
import itertools
import zlib
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

SOURCES = {
    "material_draw": "draw_material_choice",
    "material_stages": "material_stages",
    "count_draw": "gather_cardinality",
    "count_grade": "gather_cardinality",
    "curve_grade": "grade_curve_assignment",
}
BANDS = (0.0, 0.5, 0.7, 0.9, 1.000001)
COMPARE = (
    ("declared", "median"),
    ("declared", "free"),
    ("declared", "measured"),
    ("count", "median"),
    ("fixed", "median"),
)


def extract(d, s, c, g, z):
    values = {}
    gather = {i for i, r in enumerate(s["labels"]) if r["kind"] == "gather"}
    if g["kinds"] != [x["kind"] for x in s["labels"]] or s["complete"] != g["complete"]:
        raise ValueError("Stale address trace")
    for k, arm in s["arms"].items():
        values[k] = {}
        for name, passes in arm.items():
            values[k][name] = len(passes)
            values[k][name + "_gather"] = len(gather.intersection(passes))
            values[k][name + "_full"] = int(
                s["complete"] and len(passes) == len(s["labels"])
            )
    for k, arm in g["arms"].items():
        stats = {
            "ideal": len(arm["good"]),
            "ideal_full": arm["full"],
            "ideal_gather": len(gather.intersection(arm["good"])),
            "site": len(arm["hits"]),
            "donor": len(arm["donor"]),
            "proposed": len(arm["sites"]),
        }
        for field, n in stats.items():
            if values.setdefault(k, {}).setdefault(field, n) != n:
                raise ValueError("Baseline disagreement")
    p = d["probability"]["declared"]
    slab = np.frombuffer(
        zlib.decompress(base64.b64decode(p["f32le"], validate=True)), dtype="<f4"
    ).reshape(p["shape"])
    prob = slab[:, 1:].sum(axis=1, dtype=np.float64)
    a, b = c["actions"]["declared"], c["actions"]["median"]
    bins = []
    for j, row in enumerate(s["labels"]):
        i = row["index"]
        band = int(np.searchsorted(BANDS, prob[i], side="right") - 1)
        if not 0 <= band < len(BANDS) - 1:
            raise ValueError("Invalid gather probability")
        bins.append(
            [band, int(bool(a[i])), int(bool(b[i])), int(j in gather), float(prob[i])]
        )
    return {"values": values, "bins": bins, "target": z["target"]}


def summary(rows):
    bands = []
    for i, (lo, hi) in enumerate(itertools.pairwise(BANDS)):
        members = [x for r in rows for x in r["bins"] if x[0] == i]
        for name in ("all", "removed", "added"):
            selected = [
                x
                for x in members
                if name == "all"
                or (name == "removed" and not x[1] and x[2])
                or (name == "added" and x[1] and not x[2])
            ]
            n = len(selected)
            bands.append(
                {
                    "lower_pct": round(lo * 100),
                    "upper_pct": round(hi * 100),
                    "support": name,
                    "n": n,
                    "predicted_milli": round(1000 * sum(x[4] for x in selected)),
                    "actual": sum(x[3] for x in selected),
                    "declared": sum(x[1] for x in selected),
                    "median": sum(x[2] for x in selected),
                }
            )
    robust = []
    for a, b in COMPARE:
        metrics = sorted(rows[0]["values"][a].keys() & rows[0]["values"][b].keys())
        delta = np.array(
            [[r["values"][a][k] - r["values"][b][k] for k in metrics] for r in rows]
        )
        intervals = cluster([r["target"] for r in rows], delta)
        for k, col, result in zip(metrics, delta.T, intervals, strict=True):
            robust.append(
                dict(
                    method=a,
                    control=b,
                    metric=k,
                    n=len(rows),
                    net=int(col.sum()),
                    **result,
                )
            )
    return {"mcheck_bands.csv": bands, "mcheck_clusters.csv": robust}


def run(root, first, published):
    private(root)
    versions = {k: inputs(root / k, "all", v)[1] for k, v in SOURCES.items()}
    source = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "cluster_plan_rules",
                "draw_port_stream",
                "material_stages",
                "gather_cardinality",
            )
        ),
        "origins": {k: digest(root / k / "all/done.json") for k in SOURCES},
    }
    out = root / "material_uncertainty"
    if published:
        if source != read(out / "protocol.json"):
            raise ValueError("Source drift")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", source)
    if not first:
        sealed(out, "first")
    rows = []
    for i in PILOT if first else range(1, 501):
        f = f"case_{i:03d}.json"
        d, s, c, g, z = [checked(root / k, v, i) for k, v in versions.items()]
        if (
            s["input"]["curve_grade"] != versions["curve_grade"][f]
            or c["input"]["material_draw"] != versions["material_draw"][f]
            or any(
                g["input"][k] != versions[k][f]
                for k in ("material_stages", "count_draw", "material_draw")
            )
        ):
            raise ValueError("Unpaired archive")
        rows.append(extract(d, s, c, g, z))
    reports = summary(rows)
    part = "first" if first else "all"
    if not published:
        finish(out, part, {}, reports)
    files = {}
    for name, data in reports.items():
        path = out / part / name
        if path.read_bytes() != render(data) or (
            published and path.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
        files[part + "/" + name] = digest(path)
        print(name, digest(path))
    if sealed(out, part) != files:
        raise ValueError("Unexpected files")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
