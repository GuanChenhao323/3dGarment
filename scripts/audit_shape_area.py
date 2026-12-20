"""Compare signed outline areas and T1 failures on every original and Role panel."""

import argparse
from pathlib import Path

import numpy as np
from audit_shape_motion import signed
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_local_shape_prior import BLIND
from guard_cut_geometry import failures
from local_shape_prior import SEED
from plan_conditional_links import private
from predict_stitch_program import digest
from score_stitch_program import parse_output

from sewable.core.geometry import Arc, Line
from sewable.gen.stitch_program import compact

RULES = {
    n: [
        ((t + 1) / 2, w / 4)
        for t, w in zip(*np.polynomial.legendre.leggauss(n), strict=True)
    ]
    for n in (3, 12, 24)
}


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def integral(edge, n):
    return sum(w * cross(edge.point(t), edge.deriv(t)) for t, w in RULES[n])


def area(edges):
    total = 0.0
    for e in edges:
        if isinstance(e, Line):
            total += cross(e.pts[0], e.pts[-1]) / 2
        elif isinstance(e, Arc):
            value = integral(e, 24)
            if not np.isclose(value, integral(e, 12), atol=1e-6, rtol=1e-9):
                raise ValueError("Arc integration error")
            total += value
        else:
            total += integral(e, 3)
    return float(total)


def run(root, published):
    private(root)
    files = []
    for name, script, h in BLIND:
        folder = root / name
        if digest(folder / "all/done.json") != h:
            raise ValueError("Wrong archive")
        files.append(inputs(folder, "all", script)[1])
    panels = []
    for i in range(1, 501):
        d, v = [
            checked(root / name, idx, i)
            for (name, _, _), idx in zip(BLIND, files, strict=True)
        ]
        u = d["entries"][d["runs"][SEED]["original"]]["draft"]
        before = d["drawings"][u]["geometry"]
        after = v["drawings"]["role"]["geometry"]
        a, b = [parse_output(compact(obj), "geometry")[0] for obj in (before, after)]
        fa, fb = [{k[0] for k in failures(p)} for p in (a, b)]
        for name, p in a.panels.items():
            q = b.panels[name]
            if p.endpoints != q.endpoints:
                raise ValueError("Changed panel order")
            peak = round(1000 * float(np.abs(q.vertices - p.vertices).sum(1).max()))
            x, y = area(p.edges), area(q.edges)
            panels.append(
                {
                    "case": i,
                    "peak": peak,
                    "chord": signed(p.vertices) * signed(q.vertices) < 0,
                    "curve": x * y < 0,
                    "before": name in fa,
                    "after": name in fb,
                }
            )
    result = []
    for tag, cohort in (
        ("all", panels),
        ("large", [x for x in panels if x["peak"] > 100000]),
        ("maximum", [max(panels, key=lambda x: x["peak"])]),
    ):
        for a in (0, 1):
            for b in (0, 1):
                selected = [x for x in cohort if x["chord"] == a and x["curve"] == b]
                result.append(
                    {
                        "subset": tag,
                        "chord_flip": a,
                        "curve_flip": b,
                        "panels": len(selected),
                        "images": len({x["case"] for x in selected}),
                        **{
                            f"fail_{l}{r}": sum(
                                x["before"] == l and x["after"] == r for x in selected
                            )
                            for l in (0, 1)
                            for r in (0, 1)
                        },
                    }
                )
    name = "shapemotion_area.csv"
    f = root / "shape_prior_report/all" / name
    data = render(result)
    if not published and not f.exists():
        with f.open("xb") as stream:
            stream.write(data)
    if (
        f.read_bytes() != data
        or published
        and (Path("reports") / name).read_bytes() != data
    ):
        raise ValueError("Counts changed")
    print(name, digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
