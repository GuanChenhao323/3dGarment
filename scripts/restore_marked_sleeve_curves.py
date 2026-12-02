"""Fit registered points on cubic sleeve caps while retaining their current seam lengths."""

import argparse
import json
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from export_repair_spec import native_edges
from scipy.optimize import minimize

from sewable.core.pattern import load_garmentcode


def cap_refs(pattern):
    found = {}
    roles = {
        f"{s}_sleeve_{h}": f"{s}_{h}torso"
        for s in ("left", "right")
        for h in ("f", "b")
    }
    for stitch in pattern.stitches:
        for s, t in ((stitch.a, stitch.b), (stitch.b, stitch.a)):
            if roles.get(s[0]) == t[0]:
                if s[0] in found or pattern.edge(s).kind != "cubic":
                    raise ValueError("Expected one cubic cap per sleeve panel")
                found[s[0]] = s
    if set(found) != set(roles):
        raise ValueError("Incomplete sleeve caps")
    return found


def fit_curve(edge, marks, *, preserve=True):
    t = np.array([p["t"] for p in marks], dtype=float)
    xy = np.array([p["xy"] for p in marks], dtype=float)
    if (
        not len(t)
        or xy.shape != (len(t), 2)
        or not np.isfinite(xy).all()
        or not np.all((t > 0) & (t < 1))
        or len(np.unique(t)) != len(t)
    ):
        raise ValueError(
            "Expected distinct interior parameters and finite 2D positions"
        )
    basis = edge.basis(t)[1:3].T
    rhs = xy - edge.point(t).reshape(-1, 2)
    start = np.array(edge.pts[1:3])
    change = np.linalg.lstsq(basis, rhs, rcond=None)[0]
    if preserve:
        length = edge.length()
        trial = edge.copy()

        def objective(x):
            delta = x.reshape(2, 2)
            residual = basis @ delta - rhs
            return (
                float(np.sum(residual**2) + 1e-6 * np.sum(delta**2)),
                (2 * basis.T @ residual + 2e-6 * delta).ravel(),
            )

        def length_diff(x):
            trial.pts[1:3] = list(start + x.reshape(2, 2))
            return trial.length() - length

        def length_grad(x):
            trial.pts[1:3] = list(start + x.reshape(2, 2))
            return np.asarray(trial.length_grad()[1:3]).reshape(-1)

        result = minimize(
            objective,
            np.zeros(4),
            jac=True,
            method="SLSQP",
            constraints=[{"type": "eq", "fun": length_diff, "jac": length_grad}],
            options={"ftol": 1e-9, "maxiter": 150},
        )
        if not result.success or abs(length_diff(result.x)) > 0.01:
            return False
        change = result.x.reshape(2, 2)
    edge.pts[1:3] = list(start + change)
    return True


def restore(spec, evidence, *, preserve=True):
    if evidence.get("units") != "mm" or not evidence.get("panels"):
        raise ValueError("Expected registered sleeve marks in millimetres")
    pattern = load_garmentcode(spec)
    refs = cap_refs(pattern)
    solved = {}
    for name, marks in evidence["panels"].items():
        solved[name] = fit_curve(pattern.edge(refs[name]), marks, preserve=preserve)
    return native_edges(spec, pattern)[0], solved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "marks", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    result, states = restore(read(a.source), read(a.marks))
    if not all(states.values()):
        raise RuntimeError("The length constraint did not converge on every marked cap")
    encoded = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    with a.output.open("xb") as f:
        f.write(encoded)
