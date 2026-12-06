"""Compare settled positions at fixed normalized material stations on each welded sleeve join."""

import argparse
from pathlib import Path

import numpy as np
from assemble_measured_sleeve_transfer import target
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table
from trace_welded_sleeve_joins import curves


def stations(rest, final):
    if len(rest) != len(final) or len(rest) < 2:
        raise ValueError("Lost indexed motion along the seam")
    steps = np.linalg.norm(np.diff(rest, axis=0), axis=1)
    if np.any(steps <= 0):
        raise ValueError("Nonpositive rest segment")
    t = np.r_[0, np.cumsum(steps)]
    t = t / t[-1]
    u = np.linspace(0, 1, 101)
    return [
        np.stack([np.interp(u, t, xyz[:, i]) for i in range(3)], axis=1)
        for xyz in (rest, final)
    ]


def compare(ref0, ref1, cand0, cand1):
    r = ref0[[0, -1]]
    c = cand0[[0, -1]]
    costs = [float(np.linalg.norm(r - x, axis=1).sum()) for x in (c, c[::-1])]
    if abs(costs[0] - costs[1]) < 1e-6:
        raise ValueError("Unresolved endpoint orientation")
    if costs[1] < costs[0]:
        cand0, cand1 = cand0[::-1], cand1[::-1]
    x0, x1 = stations(ref0, ref1)
    y0, y1 = stations(cand0, cand1)
    before = y0 - x0
    after = y1 - x1
    motion = (y1 - y0) - (x1 - x0)
    # Trapezoidal weights for equally spaced fractions of rest arclength.
    w = np.ones(len(x0))
    w[[0, -1]] = 0.5
    w /= w.sum()

    def ip(a, b):
        return float(np.sum(w * np.sum(a * b, axis=1)))

    terms = [ip(before, before), ip(motion, motion), 2 * ip(before, motion)]
    if not np.isclose(sum(terms), ip(after, after), atol=1e-8, rtol=1e-10):
        raise ValueError("Displacement decomposition failed")
    return {
        "rest_rms_mm": np.sqrt(terms[0]),
        "settled_rms_mm": np.sqrt(ip(after, after)),
        "differential_motion_rms_mm": np.sqrt(terms[1]),
        "cross_term_mm2": terms[2],
        "pose_peak_mm": float(np.linalg.norm(after, axis=1).max()),
        "orientation_margin_mm": abs(costs[1] - costs[0]),
    }


def run(a):
    spec, _ = target(a)
    res = load_yaml(a.assembly / "release_config.yaml")["sim"]["config"][
        "resolution_scale"
    ]
    ref0, ref1 = (curves(spec, res, final) for final in (False, True))
    routes = {
        r["method"]: r["cut"]
        for r in table(a.assembly / "routes.csv")
        if r["stage"] == "edit"
    }
    rows = []
    for r in table(a.assembly / "assemblies.csv"):
        if r["cut"] != routes[r["method"]]:
            raise ValueError("Mismatched native cut")
        if r["method"] == "target" or r["valid"] != "1":
            continue
        if r["completed"] != "1" or any(
            r[k] != "0" for k in ("cloth_pairs", "avatar_pairs", "inside_vertices")
        ):
            raise ValueError("Inconsistent drape acceptance")
        (cand,) = (a.assembly / "cuts" / r["cut"]).glob("*_specification.json")
        c0, c1 = (curves(cand, res, final) for final in (False, True))
        if not set(ref0) == set(ref1) == set(c0) == set(c1):
            raise ValueError("Lost material seam")
        for key in sorted(ref0):
            rows.append(
                {
                    "method": r["method"],
                    "panel_a": key[0][0],
                    "edge_a": key[0][1],
                    "panel_b": key[1][0],
                    "edge_b": key[1][1],
                    **compare(ref0[key], ref1[key], c0[key], c1[key]),
                }
            )
    if not rows:
        raise ValueError("No accepted candidate")
    atomic_table(a.output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembly", type=Path)
    p.add_argument("output", type=Path)
    run(p.parse_args())
