"""Supplement frozen T1 scores with a line versus Bezier interior crossing test."""

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_edit_readback import rows_for
from draw_port_stream import checked
from execute_message_edit import parent, replay
from grade_edit_readback import ARMS
from plan_conditional_links import private
from predict_stitch_program import read
from transfer_edit_readback import sources
from verify_boundary_lengths import triangulate

from sewable.compile.geom import self_intersections
from sewable.core.geometry import decimate_min_spacing


def intersections(line, curve):
    direction = line.end - line.start
    length = np.linalg.norm(direction)
    if length < 1e-8:
        return 0
    u = direction / length
    v = np.array([-u[1], u[0]])
    p = np.asarray(curve.pts) - line.start
    h = p @ v
    if h.min() >= 0 or h.max() <= 0 or (p @ u).max() <= 0 or (p @ u).min() >= length:
        return 0
    if curve.kind == "quadratic":
        a, b, c = h
        coeff = [a, 2 * (b - a), a - 2 * b + c]
    elif curve.kind == "cubic":
        a, b, c, d = h
        coeff = [a, 3 * (b - a), 3 * (c - 2 * b + a), d - 3 * c + 3 * b - a]
    else:
        raise ValueError("Expected a Bezier segment")
    result = 0
    roots = np.polynomial.polynomial.polyroots(coeff)
    for i, t in enumerate(roots):
        if abs(t.imag) > 1e-9 or not 0 < t.real < 1:
            continue
        t = float(t.real)
        # Check opposite signs on a bracket inside the parameter domain.
        # Do not count endpoint contacts, coincidence or numerical double roots.
        step = min(
            1e-4,
            t / 2,
            (1 - t) / 2,
            *(abs(t - r) / 3 for j, r in enumerate(roots) if j != i),
        )
        points = curve.point(np.array([t - step, t, t + step])) - line.start
        low, mid, high = points @ v
        along = points[1] @ u
        if (
            1e-7 < along < length - 1e-7
            and abs(mid) < 1e-7
            and min(low, high) < -1e-9
            and max(low, high) > 1e-9
        ):
            result += 1
    return result


def inspect(p, mesh_failed):
    marks = {}
    for name, panel in p.panels.items():
        curves = [e for e in panel.edges if e.kind in ("quadratic", "cubic")]
        n = sum(
            intersections(e, c) for e in panel.edges if e.kind == "line" for c in curves
        )
        if n:
            poly = panel.outline(0.1)
            dec = decimate_min_spacing(np.vstack([poly, poly[:1]]), 1.0)[:-1]
            marks[name] = (
                n,
                len(self_intersections(poly)),
                len(self_intersections(dec)),
            )
    same_panel = 0
    if mesh_failed:
        for spacing in (25, 10):
            _, problems, _ = triangulate(p, spacing)
            if len(problems) == 1 and any(
                problems[0].startswith(name + ": boundary segment ") for name in marks
            ):
                same_panel += 1
    return {
        "crossed": int(bool(marks)),
        "roots": sum(a for a, _, _ in marks.values()),
        "raw": sum(b for _, b, _ in marks.values()),
        "simplified": sum(c for _, _, c in marks.values()),
        "mesh_failed": int(mesh_failed),
        "both_spacings": int(same_panel == 2),
    }


def run(root, first):
    private(root)
    info, files, gf, _ = sources(root)
    out = root / "edit_transfer"
    _, ff = inputs(out, "all", "transfer_edit_readback")
    if read(out / "protocol.json") != info:
        raise ValueError("Transfer changed")
    rows = {k: [] for k in ARMS}
    for i in range(113, 121 if first else 501):
        row = checked(out, ff, i)
        if row["input"] != gf[f"case_{i:03d}.json"]:
            raise ValueError("Changed source")
        if row["status"] != "stable":
            continue
        d, e, v, _ = rows_for(root, files, i)
        p = parent(d, e)[0]
        draw = checked(root / "readback_draw", files["readback_draw"], i)
        steps = {
            "stored": v["steps"]["edit"],
            "repeat": v["steps"]["repeat"],
            **draw["steps"],
        }
        for k, r in row["results"].items():
            if "rest" not in r:
                continue
            rest = r["rest"]
            bad = "failure" in rest or rest["issues"] > 0
            a = inspect(replay(p, steps[k]), bad)
            a.update(
                hit_crossed=r["hit"] * a["crossed"],
                full_crossed=r["full"] * a["crossed"],
            )
            rows[k].append(a)
    return [
        dict(
            method=k,
            tested=len(g),
            **{field: sum(r[field] for r in g) for field in g[0]},
        )
        for k, g in rows.items()
        if g
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    opts = ap.add_mutually_exclusive_group()
    opts.add_argument("--first", action="store_true")
    opts.add_argument("--published", action="store_true")
    args = ap.parse_args()
    table = run(args.root, args.first)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    if args.published:
        if (
            buf.getvalue().encode("ascii")
            != Path("reports/edit_crossings.csv").read_bytes()
        ):
            raise ValueError("Different diagnostic")
        print("verified", sum(r["tested"] for r in table))
    else:
        sys.stdout.write(buf.getvalue())
