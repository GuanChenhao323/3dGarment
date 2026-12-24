"""Locate shape failures of the archived free interval refits."""

import argparse
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json

from experiments.structure import grade_free_run_transfer as prev
from experiments.structure import predict_free_run_transfer as src
from sewable.core.geometry import CubicBezier

SPEC = Path("docs/free-run-guard.md")
STUDY = "audit_free_run_guard"
old = prev.old
ARCHIVES = {
    src.STUDY: prev.ARCHIVES[src.STUDY],
    "draw": src.prior.DRAW,
    prev.STUDY: "7ea19c3fc6b3c903a2e328eae468480aa6a491b7eaa62407b6be154d2b9982f8",
}


def turn(a, b):
    u = np.asarray(a.deriv(1.0)).reshape(2)
    v = np.asarray(b.deriv(0.0)).reshape(2)
    return math.degrees(math.atan2(abs(u[0] * v[1] - u[1] * v[0]), float(u @ v)))


def pointset(edges, ts, res):
    points = np.vstack(
        [
            np.asarray(e.point(float(t))).reshape(2)
            for e in edges
            for t in np.linspace(0, 1, res)
        ]
    )
    arc = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if not arc[-1] > 1e-6:
        raise ArithmeticError
    return np.stack(
        [np.interp(ts * arc[-1], arc, points[:, i]) for i in range(2)], axis=1
    )


def audit_fit(x, y, w, accepted):
    if min(w) <= 1e-6:
        raise ArithmeticError
    angles = [turn(a, b) for a, b in pairwise(x)]
    ratios = np.r_[0.0, np.cumsum(w) / sum(w)]
    t = np.linspace(0.0, 1.0, 65)
    B = np.column_stack([math.comb(3, j) * (1 - t) ** (3 - j) * t**j for j in range(4)])
    parts = []
    for u, v in pairwise(ratios):
        pts = pointset(x, u + (v - u) * t, 257)
        if np.linalg.norm(pts[0] - pts[-1]) < 1e-3:
            raise ArithmeticError
        rhs = pts - B[:, [0, 3]] @ pts[[0, -1]]
        ctrl = np.linalg.pinv(B[:, 1:3]) @ rhs
        parts.append(CubicBezier(pts[0], *ctrl, pts[-1]))
    if accepted is not None:
        np.testing.assert_allclose(
            accepted, [p.pts for p in parts], atol=1e-7, rtol=1e-10
        )
    post = [p.copy() for p in parts]
    post[0].pts[0] = y[0].start
    post[-1].pts[-1] = y[-1].end

    def assess(samples, n):
        ts = np.linspace(0, 1, n)
        pre, end = [
            float(
                np.max(
                    np.linalg.norm(
                        pointset(a, ts, samples) - pointset(b, ts, samples), axis=1
                    )
                )
            )
            for a, b in ((x, parts), (y, post))
        ]
        return {
            "initial_um": round(pre * 1000),
            "final_um": round(end * 1000),
            "initial": int(pre > 3),
            "final": int(end > 3),
        }

    a = assess(257, 513)
    d = assess(513, 1025)
    return {
        **a,
        "angle": round(max(angles, default=0), 5),
        "dense": d,
        "status": "initial" if a["initial"] else "final" if a["final"] else "pass",
    }


def audit(r, g, s):
    case = r["responses"]["geometry"]
    items = case["requests"]
    accepted = {(p, tuple(z)): v for p, z, v in case["patches"]}
    seq = []
    if items:
        p, q, _ = src.vector(g)
        for name, ids, w in items:
            x, y = [[obj.panels[name].edges[j] for j in ids] for obj in (p, q)]
            try:
                v = audit_fit(x, y, w, accepted.get((name, tuple(ids))))
            except ArithmeticError:
                v = {"status": "degenerate"}
            seq.append(
                {
                    "kind": "merge" if len(ids) > len(w) else "split",
                    "before": len(ids),
                    "after": len(w),
                    **v,
                }
            )
    if sum(v["status"] != "pass" for v in seq) != case["skips"].get("guard", 0) or len(
        accepted
    ) + sum(case["skips"].values()) != len(seq):
        raise ValueError("Different guard")
    return {"edges": s["edges"], "edits": seq}


def tables(rows):
    result = []
    for tag in ("all", "edges"):
        cases = [r for r in rows if tag == "all" or r[tag]]
        for k in ("all", "merge", "split"):
            group = [
                r
                for r in cases
                if any(k == "all" or x["kind"] == k for x in r["edits"])
            ]
            edits = [
                x for r in group for x in r["edits"] if k == "all" or x["kind"] == k
            ]
            valid = [x for x in edits if x["status"] != "degenerate"]
            blocked = [x for x in valid if x["status"] != "pass"]
            result.append(
                {
                    "subset": tag,
                    "kind": k,
                    "n": len(cases),
                    "drawings": len(group),
                    "requested": len(edits),
                    **{
                        f: sum(x["status"] == f for x in edits)
                        for f in ("initial", "final", "pass", "degenerate")
                    },
                    "both": sum(x["initial"] * x["final"] for x in valid),
                    "turn45": sum(x["angle"] >= 45 for x in blocked),
                    "median_initial_um": round(
                        np.median([x["initial_um"] for x in blocked])
                    )
                    if blocked
                    else "na",
                    "max_initial_um": max(
                        [x["initial_um"] for x in blocked], default="na"
                    ),
                    "refinement_changes": sum(
                        any(x[m] != x["dense"][m] for m in ("initial", "final"))
                        for x in valid
                    ),
                }
            )
    return {"free_run_guard.csv": result}


def run(root, published):
    private(root)
    archives = [(root / d, old.src.orig.bind(root / d, h)) for d, h in ARCHIVES.items()]
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            old.base.check(out, part)
        if part == "all":
            old.base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            payload = audit(*[checked(d, ff, i) for d, ff in archives])
            obj = {"rank": i, "source": digest(out / "protocol.json"), **payload}
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Changed grade")
            files[f.name] = digest(f)
            rows.append(obj)
            if i % 100 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        old.base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root",):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
