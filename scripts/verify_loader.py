#!/usr/bin/env python
"""Check sewable.core.load_garmentcode against pygarment's own reading of the same spec files.

    PYTHONPATH=~/GarmentCode python scripts/verify_loader.py --specs ~/cache/gcd_pilot200 [--limit 200] [--out FILE]

For every panel edge, pygarment's `BasicPattern._edge_as_curve` (svgpathtools, the reader GarmentCode itself uses)
gives a reference arc length in cm; ours is `Pattern.edge(...).length()` in mm. Edges are paired through the CW->CCW
reversal map, so this checks in one pass: cm->mm scaling, relative control-point conversion, the circle-arc
parameter convention (length AND side: the edge midpoint is compared too) and the reversal remap.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    import numpy as np
    from pygarment.garmentcode.edge import CurveEdge, Edge
    from pygarment.garmentcode.edge_factory import CircleEdgeFactory
    from sewable.core import load_garmentcode

    def reference(verts, e):
        """pygarment's own edge object for a serialised edge (garmentcode/edge.py; the objects GCD was assembled from)."""
        s, t = list(verts[e["endpoints"][0]]), list(verts[e["endpoints"][1]])
        cv = e.get("curvature")
        if not cv:
            return Edge(s, t), "line", lambda ed: ed.midpoint()
        if isinstance(cv, list):
            cv = {"type": "quadratic", "params": [cv]}
        if cv["type"] == "circle":
            r, la, right = cv["params"]
            return CircleEdgeFactory.from_points_radius(s, t, r, large_arc=bool(la), right=bool(right)), "circle", \
                lambda ed: ed.midpoint()
        ed = CurveEdge(s, t, control_points=cv["params"], relative=True)
        return ed, cv["type"], lambda ed: list(np.real([ed.as_curve().point(0.5)])) + list(np.imag([ed.as_curve().point(0.5)]))

    files = []
    for dirpath, _d, fs in os.walk(Path(a.specs).expanduser(), followlinks=True):
        files += [Path(dirpath) / f for f in fs if f.endswith("_specification.json")]
    files = sorted(files)[: a.limit]
    worst = []
    by_type = collections.defaultdict(lambda: [0, 0.0, 0.0])      # n, max |dL|, max midpoint distance (mm)
    arc_src = collections.Counter()
    for f in files:
        spec = json.loads(f.read_text())
        scale = 1000.0 / float(spec["properties"]["units_in_meter"])     # file units -> mm
        ours = load_garmentcode(f)
        for name, pj in spec["pattern"]["panels"].items():
            panel = ours.panels[name]
            n = len(pj["edges"])
            emap = panel.copy().reverse() if panel.meta.get("reversed") else {i: i for i in range(n)}
            for i, e in enumerate(pj["edges"]):
                ref, kind, mid = reference(pj["vertices"], e)
                L_ref = float(ref.length()) * scale
                M_ref = np.asarray(mid(ref), dtype=float) * scale
                edge = panel.edges[emap[i]]
                L = float(edge.length())
                # chord-midpoint of the arc / parameter midpoint of the Bezier: t = 0.5 in both representations
                # (a reversed edge runs backwards, t = 0.5 is the same point)
                M = np.asarray(edge.point(0.5), dtype=float)
                if kind == "circle":
                    arc_src[getattr(edge, "meta_src", "?")] += 1
                dL, dM = abs(L - L_ref), float(np.linalg.norm(M - M_ref))
                bt = by_type[kind]
                bt[0] += 1
                bt[1] = max(bt[1], dL)
                bt[2] = max(bt[2], dM)
                worst.append((max(dL, dM), dL, dM, f.parent.name, name, i, kind, L, L_ref, e.get("curvature")))
    worst.sort(key=lambda t: -t[0])
    out = {"n_files": len(files),
           "by_type": {k: {"n": v[0], "max_abs_dL_mm": v[1], "max_midpoint_dist_mm": v[2]} for k, v in by_type.items()},
           "arc_radius_reading": dict(arc_src),
           "worst": [dict(zip(("score", "dL_mm", "dMid_mm", "sample", "panel", "spec_edge", "type", "ours_mm",
                               "pygarment_mm", "curvature"), w)) for w in worst[:12]]}
    s = json.dumps(out, indent=1, default=str)
    print(s)
    if a.out:
        Path(a.out).expanduser().write_text(s)


if __name__ == "__main__":
    main()
