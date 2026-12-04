"""Find two published-sleeve CAD outlines with identical front-cap lengths and two-thirds points."""

import argparse
from pathlib import Path

import numpy as np
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from sleeve_curve_witness import MARKS, arc_length
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from test_sleeve_curve_witness import front_caps, set_caps

from sewable.core.geometry import polygon_self_intersections, signed_area
from sewable.core.pattern import load_garmentcode


def other_root(c, chord):
    b = MARKS[1]
    axis = np.array([-b[1], b[0]]) / np.linalg.norm(b)
    limit = 0.35 * chord
    length = arc_length(c, chord)

    def trial(t):
        x = c.copy()
        x[:, 1] += axis * t
        return x

    def residual(t):
        return arc_length(trial(t), chord) - length

    mid = minimize_scalar(residual, bounds=(-limit, limit), method="bounded").x
    far = limit if mid > 0 else -limit
    if abs(mid) < 1e-5 or residual(mid) >= -1e-8 or residual(far) <= 0:
        return None
    t = brentq(residual, *sorted((mid, far)))
    return trial(t)


def independent_length(edge):
    differences = 3 * np.diff(np.asarray(edge.pts), axis=0)

    def speed(t):
        weights = np.array([(1 - t) ** 2, 2 * t * (1 - t), t * t])
        return float(np.linalg.norm(weights @ differences))

    value, error = quad(speed, 0.0, 1.0, epsabs=1e-10, epsrel=1e-12)
    if error > 1e-7:
        raise ValueError("Adaptive arclength integral failed to converge")
    return value


def simple(p):
    points = [e.point(t) for e in p.edges for t in np.linspace(0, 1, 65)[:-1]]
    poly = np.asarray(points)
    return abs(signed_area(poly)) > 0 and not polygon_self_intersections(poly)


def run(a):
    rows = []
    for n, h, c, _ in roster(a):
        if h != "plain":
            continue
        folder = a.data.joinpath(*c["gid"].split("__"))
        sid = folder.name
        sp = folder / (sid + "_specification.json")
        if digest(sp) != c["spec"]:
            raise ValueError("Source changed")
        doc = read(sp)
        pat = load_garmentcode(doc)
        arm = (
            10
            * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        roles = front_caps(pat, arm)
        row = {"rank": n, "status": "unsupported", "over_six": 0}
        rows.append(row)
        if not roles:
            continue
        changes = {
            s: other_root(f.coordinates(pat.edge(ref)), f.chord)
            for s, (ref, f) in roles.items()
        }
        if any(v is None for v in changes.values()):
            row["status"] = "no_second_bilateral_root"
            continue
        alt = load_garmentcode(set_caps(doc, pat, roles, changes))
        if not all(
            simple(x.panels[ref[0]]) for ref, _ in roles.values() for x in (pat, alt)
        ):
            row["status"] = "sampled_outline_invalid"
            continue
        gaps = []
        lengths = []
        marks = []
        independent = []
        other_marks = []
        for ref, f in roles.values():
            e, g = pat.edge(ref), alt.edge(ref)
            gaps.append(edge_bounds(e, g, 0.02, 0))
            lengths.append(abs(e.length() - g.length()))
            t = 1 / 3 if f.reverse else 2 / 3
            marks.append(float(np.linalg.norm(e.point(t) - g.point(t))))
            independent.append(abs(independent_length(e) - independent_length(g)))
            other_marks.append(float(np.linalg.norm(e.point(1 - t) - g.point(1 - t))))
        if max(lengths + independent) > 1e-5 or max(marks) > 1e-5:
            raise ValueError(
                "Lengths or two-dimensional marks disagree after native roundtrip"
            )
        lo = max(v[0] for v in gaps)
        row.update(
            status="matched",
            max_length_error_mm=max(lengths),
            adaptive_length_error_mm=max(independent),
            min_one_third_separation_mm=min(other_marks),
            max_mark_error_mm=max(marks),
            profile_low_mm=lo,
            profile_high_mm=max(v[1] for v in gaps),
            over_six=int(lo > 6),
        )
    save(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "study", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
