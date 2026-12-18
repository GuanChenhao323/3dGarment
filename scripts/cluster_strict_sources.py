"""Report paired development uncertainty when repeated target patterns travel together."""

import argparse
import hashlib
import json
from pathlib import Path

from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from draw_strict_sources import SELECTORS, SOURCES
from grade_program_peers import study
from grade_strict_sources import DRAWN
from paired_controls import references
from paired_program_peers import archive
from predict_stitch_program import digest
from seam_fragments import signature
from stitch_topology import contour_key, structure

LOCK = "db495f77ee7a3f79449188309b193e9c3dccb5ce21110a539e18a8675c6cf166"
CONTROLS = [m for m in SOURCES if m != "emitted"]
METRICS = ("clean", "joint", "common_joint", "t2")
CONTRASTS = [(k, m, f) for k in SELECTORS for m in CONTROLS for f in METRICS]


def differences(rows):
    return [[s[k]["emitted"][f] - s[k][m][f] for k, m, f in CONTRASTS] for s in rows]


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Different cohort")
    summaries = []
    for grouping in ("exact", "runs"):
        labels = [r[grouping] for r in rows]
        vals = cluster(labels, [r["delta"] for r in rows])
        for (k, m, f), v in zip(CONTRASTS, vals, strict=True):
            summaries.append(
                {"grouping": grouping, "selector": k, "control": m, "metric": f, **v}
            )
    return {"strict_source_clusters.csv": summaries}


def run(val, refs, draw, lookup, root, first, published):
    cases, _, df, lf = study(val, refs, draw, lookup)
    src = root / "edge_balance/strict_sources"
    meta, gi = inputs(src / "grade", "all", "grade_strict_sources")
    _, di = inputs(src, "all", "draw_strict_sources")
    if (
        digest(src / "grade/all/done.json") != LOCK
        or digest(src / "all/done.json") != DRAWN
    ):
        raise ValueError("Changed predictions")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "score": LOCK,
        "refs": digest(refs),
        "helpers": {
            **meta["helpers"],
            **signature(
                ("grade_strict_sources", "cluster_plan_rules", "stitch_topology")
            ),
        },
    }
    out = src / "clusters"
    if published:
        prev, ff = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, ff, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed inference")
        print("Verified clustered development comparisons")
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        r = checked(src / "grade", gi, i)
        if r["input"][0] != di[name]:
            raise ValueError("Different rank")
        g = targets[cases[i - 1]["garment_id"]]
        topology = structure(json.loads(g["geometry_text"]))
        labels = {
            tag: hashlib.sha256(repr(contour_key(*topology, flag)).encode()).hexdigest()
            for tag, flag in (("exact", False), ("runs", True))
        }
        return {
            "input": [gi[name], df[name], lf[name]],
            "delta": differences([r["scores"]])[0],
            **labels,
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
