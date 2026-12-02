"""Move a stitch subdivision along a verified cubic sleeve cap without changing its outline."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from export_repair_spec import native_edges
from probe_program_cap_ambiguity import canonical
from sewable.core.geometry import CubicBezier
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def split(points, t):
    a, b, c, d = points
    ab, bc, cd = (1 - t) * a + t * b, (1 - t) * b + t * c, (1 - t) * c + t * d
    abc, bcd = (1 - t) * ab + t * bc, (1 - t) * bc + t * cd
    mid = (1 - t) * abc + t * bcd
    return np.array((a, ab, abc, mid)), np.array((mid, bcd, cd, d))


def joined_cubic(a, b):
    if a.kind != "cubic" or b.kind != "cubic":
        return None
    left = np.linalg.norm(a.end - a.pts[-2])
    right = np.linalg.norm(b.pts[1] - b.start)
    if min(left, right) < 1e-9:
        return None
    t = left / (left + right)
    points = np.array(
        [
            a.start,
            a.start + (a.pts[1] - a.start) / t,
            b.end + (b.pts[-2] - b.end) / (1 - t),
            b.end,
        ]
    )
    test = split(points, t)
    residual = max(
        float(np.linalg.norm(u - v.pts, axis=1).max())
        for u, v in zip(test, (a, b), strict=True)
    )
    return points, residual


def redistribute(spec, policy):
    if policy not in ("proportional", "equal_short", "limit_short"):
        raise ValueError("Unknown partition rule")
    pat = load_garmentcode(spec)
    primaries = {s[0]: s for s, _ in cap_edges(canonical(pat)).values()}
    torso = {t[0] for _, t in cap_edges(canonical(pat)).values()}
    partners = defaultdict(dict)
    for stitch in pat.stitches:
        for sleeve, body in ((stitch.a, stitch.b), (stitch.b, stitch.a)):
            if sleeve[0] in primaries and body[0] in torso:
                partners[sleeve[0]][sleeve[1]] = body
    audit = []
    for name, body in sorted(partners.items()):
        if len(body) != 2:
            continue
        panel = pat.panels[name]
        i, j = sorted(body)
        if panel.endpoints[j][1] == panel.endpoints[i][0]:
            i, j = j, i
        if panel.endpoints[i][1] != panel.endpoints[j][0]:
            continue
        a, b = panel.edges[i], panel.edges[j]
        joined = joined_cubic(a, b)
        if joined is None:
            continue
        pts, err = joined
        row = dict(panel=name, reconstruction_mm=err, applied=False)
        audit.append(row)
        if err > 0.05:
            continue
        total = CubicBezier(*pts).length()
        first, second = (pat.edge(body[k]).length() for k in (i, j))
        target = total * first / (first + second)
        minor = j if i == primaries[name][1] else i
        if policy != "proportional":
            old = panel.edges[minor].length()
            equal = pat.edge(body[minor]).length()
            if policy == "limit_short" and abs(old - equal) <= 3:
                continue
            new = (
                equal
                if policy == "equal_short"
                else equal + np.clip(old - equal, -2.99, 2.99)
            )
            target = new if minor == i else total - new
        if not 0 < target < total:
            continue
        t = brentq(lambda x: CubicBezier(*split(pts, x)[0]).length() - target, 0.0, 1.0)
        left, right = split(pts, t)
        idx = panel.endpoints[i][1]
        panel.vertices[idx] = left[-1]
        panel.edges[i] = CubicBezier(*left)
        panel.edges[j] = CubicBezier(*right)
        panel.sync_edges()
        row.update(applied=True, short_length_mm=panel.edges[minor].length())
    return (
        native_edges(spec, pat)[0] if any(r["applied"] for r in audit) else spec
    ), audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--policy",
        choices=("proportional", "equal_short", "limit_short"),
        default="proportional",
    )
    a = p.parse_args()
    result, audit = redistribute(json.loads(a.spec.read_text()), a.policy)
    with a.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(json.dumps(audit))
