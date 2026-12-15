"""Separate panel and boundary assignment errors on exact named topologies."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import name
from audit_boundary_bundles import restore
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.eval.metrics import (
    _edge_samples,
    chamfer_2d,
    match_edges,
    match_panels,
    panel_outline,
    polygon_centroid,
)
from sewable.gen.stitch_program import compact


def cyclic(cost):
    n = len(cost)
    if not n or cost.shape != (n, n) or not np.isfinite(cost).all():
        raise ValueError("Invalid matrix")
    return min(range(n), key=lambda k: sum(cost[i, (i + k) % n] for i in range(n)))


def compare(p, gt, slots, old):
    names = {name(i): k[0] for i, k in enumerate(sorted(slots))}
    if set(p.panels) != set(names) or set(gt.panels) != set(names.values()):
        raise ValueError("Changed slots")
    geo = match_panels(p, gt)["pairs"]
    mapper = {k: {} for k in ("geometry", "named", "cyclic", "ordinal")}
    for a, b, _ in geo:
        for i, j in match_edges(p.panels[a], gt.panels[b]).items():
            mapper["geometry"][a, i] = (b, j)
    for a, b in names.items():
        u, v = p.panels[a], gt.panels[b]
        x, y = [_edge_samples(t, polygon_centroid(panel_outline(t))) for t in (u, v)]
        z = cyclic(np.array([[chamfer_2d(l, r) for r in y] for l in x]))
        for i, j in match_edges(u, v).items():
            mapper["named"][a, i] = (b, j)
            mapper["cyclic"][a, i] = (b, (i + z) % len(y))
            mapper["ordinal"][a, i] = (b, i)
    targets = {frozenset((tuple(s.a), tuple(s.b))) for s in gt.stitches}
    if len(targets) != len(p.stitches) or len(targets) != len(gt.stitches):
        raise ValueError("Stitch count")
    totals = {
        "requests": len(targets),
        "different_panel": int(any(names[a] != b for a, b, _ in geo)),
    }
    for k, m in mapper.items():
        n = sum(
            frozenset((m.get(tuple(s.a)), m.get(tuple(s.b)))) in targets
            for s in p.stitches
        )
        totals[k + "_match"] = n
        totals[k + "_complete"] = int(n == len(targets))
    if (
        totals["geometry_match"] != old["all_match"]
        or totals["geometry_complete"] != old["complete"]
        or not totals["ordinal_complete"]
    ):
        raise ValueError("Cannot reproduce correspondence")
    return totals, {k: sorted(m.items()) for k, m in mapper.items()}


def run(paired, refs, root, out, first):
    def source(k, script):
        return inputs(root / k, "all", script)

    am, af = source("audit", "audit_boundary_bundles")
    dm, df = source("draw", "draw_boundary_bundles")
    bm, bf = source("blind", "decode_boundary_bundles")
    cm, cf = source("claims", "score_bundle_claims")
    rm, rf = source("roles", "read_bundle_roles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and cm["refs"] == am["refs"] == digest(refs)
        and dm["paired"] == bm["paired"] == digest(paired / "paired.json")
        and bm["fit"] == am["fit"] == digest(root / "fit/all/done.json")
        and rm["draw"] == digest(root / "draw/all/done.json")
        and cm["roles"] == digest(root / "roles/all/done.json")
    ):
        raise ValueError("Wrong sources")
    net = read(root / "fit/all/done.json")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_port_stream",
                    "score_coupled_images",
                    "audit_boundary_bundles",
                    "score_stitch_program",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "sources": [
                digest(root / k / "all/done.json")
                for k in ("audit", "claims", "draw", "blind")
            ],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "diagnose_bundle_correspondence")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112:500], 113):
        k = f"case_{i:03d}.json"
        a = checked(root / "audit", af, i)
        if not a["results"]["joint"]["named_exact"] or (
            first and "new_graph" not in a["tags"]
        ):
            continue
        d = checked(root / "draw", df, i)
        pred = checked(root / "blind", bf, i)
        c = checked(root / "claims", cf, i)
        r = checked(root / "roles", rf, i)
        if not (
            a["input"] == d["input"] == bf[k]
            and c["roles"] == rf[k]
            and r["draw"] == df[k]
            and c["tags"] == a["tags"]
        ):
            raise ValueError("Mixed ranks")
        slots, _ = restore(net, pred["plans"]["joint"], False)
        obj = d["entries"][d["owners"]["joint"]]["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        gt, _ = reference(ref)
        values, proof = compare(p, gt, slots, c["claims"]["predicted"])
        row = {
            "rank": i,
            "source": stamp,
            "claims": cf[k],
            "tags": a["tags"],
            "values": values,
            "proof": proof,
        }
        row = json.loads(compact(row))
        if pilot and k in pilot and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / k, row)
        files[k] = digest(out / k)
        rows.append(row)
    if len(rows) != (2 if first else 99):
        raise ValueError("Unexpected named population")
    report = []
    for s in ("all", "unseen", "new_graph"):
        g = [v["values"] for v in rows if s in v["tags"]]
        report.append(
            dict(support=s, n=len(g), **{k: sum(v[k] for v in g) for k in g[0]})
        )
    finish(out, "first" if first else "all", files, {"scores.csv": report})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["paired", "refs", "root", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
