"""Fit registered points on cubic sleeve caps while retaining their current seam lengths."""

import argparse
import json
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from export_repair_spec import native_edges
from scipy.optimize import brentq, minimize

from sewable.core.geometry import GL_T, GL_W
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


def partial_length(edge, t):
    return float(t * (GL_W @ np.linalg.norm(edge.deriv(t * GL_T), axis=1)))


def station_parameter(edge, fraction):
    return brentq(
        lambda t: partial_length(edge, t) - fraction * edge.length(), 0.0, 1.0
    )


def fit_arc_stations(edge, fractions, xy, tolerance):
    """Vary both handles and the unknown curve parameters of the measured stations."""
    trial = edge.copy()
    start = np.asarray(edge.pts[1:3])
    base = edge.length()
    initial = np.r_[np.zeros(4), [station_parameter(edge, f) for f in fractions]]

    def update(x):
        trial.pts[1:3] = list(start + x[:4].reshape(2, 2))

    def objective(x):
        update(x)
        ts = x[4:]
        residual = trial.point(ts).reshape(-1, 2) - xy
        ctrl = 2 * trial.basis(ts)[1:3] @ residual
        tangent = trial.deriv(ts).reshape(-1, 2)
        gradient = np.r_[
            ctrl.ravel() + 2e-6 * x[:4], 2 * np.sum(tangent * residual, axis=1)
        ]
        return float(np.sum(residual**2) + 1e-6 * (x[:4] @ x[:4])), gradient

    def station_errors(x):
        update(x)
        return (
            np.array([partial_length(trial, t) for t in x[4:]])
            - fractions * trial.length()
        )

    def station_gradient(x):
        update(x)
        full = np.asarray(trial.length_grad()[1:3])
        jac = np.zeros((len(fractions), len(x)))
        for i, (frac, t) in enumerate(zip(fractions, x[4:], strict=True)):
            nodes = t * GL_T
            v = trial.deriv(nodes)
            unit = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            partial = t * (trial.dbasis(nodes)[1:3] * GL_W) @ unit
            jac[i, :4] = (partial - frac * full).ravel()
            jac[i, 4 + i] = np.linalg.norm(trial.deriv(t))
        return jac

    constraints = [{"type": "eq", "fun": station_errors, "jac": station_gradient}]

    def length_error(x):
        update(x)
        return trial.length() - base

    def length_derivative(x):
        update(x)
        return np.r_[
            np.asarray(trial.length_grad()[1:3]).ravel(), np.zeros(len(fractions))
        ]

    if tolerance == 0:
        constraints.append(
            {"type": "eq", "fun": length_error, "jac": length_derivative}
        )
    elif tolerance is not None:
        signs = np.array([-1.0, 1.0])
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x: tolerance + signs * length_error(x),
                "jac": lambda x: signs[:, None] * length_derivative(x),
            }
        )
    result = minimize(
        objective,
        initial,
        jac=True,
        method="SLSQP",
        constraints=constraints,
        bounds=[(None, None)] * 4 + [(1e-8, 1 - 1e-8)] * len(fractions),
        options={"ftol": 1e-9, "maxiter": 200},
    )
    if (
        not result.success
        or max(abs(station_errors(result.x))) > 0.01
        or (tolerance is not None and abs(length_error(result.x)) > tolerance + 0.01)
    ):
        return False
    edge.pts[1:3] = list(start + result.x[:4].reshape(2, 2))
    return True


def fit_curve(edge, marks, *, preserve=True, tolerance=0.0):
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Expected a finite nonnegative seam length budget")
    if marks and all("arc_fraction" in p and "t" not in p for p in marks):
        fractions = np.array([p["arc_fraction"] for p in marks], dtype=float)
        xy = np.array([p["xy"] for p in marks], dtype=float)
        if (
            xy.shape != (len(fractions), 2)
            or not np.isfinite(xy).all()
            or not np.all((fractions > 0) & (fractions < 1))
            or len(np.unique(fractions)) != len(fractions)
        ):
            raise ValueError("Invalid arc-length stations")
        return fit_arc_stations(edge, fractions, xy, tolerance if preserve else None)
    if tolerance or any("arc_fraction" in p for p in marks):
        raise ValueError("Use consistent arc fractions for bounded-length fits")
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


def restore(spec, evidence, *, preserve=True, tolerance=0.0):
    if evidence.get("units") != "mm" or not evidence.get("panels"):
        raise ValueError("Expected registered sleeve marks in millimetres")
    pattern = load_garmentcode(spec)
    refs = cap_refs(pattern)
    solved = {}
    for name, marks in evidence["panels"].items():
        solved[name] = fit_curve(
            pattern.edge(refs[name]), marks, preserve=preserve, tolerance=tolerance
        )
    return native_edges(spec, pattern)[0], solved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "marks", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--length-tolerance-mm",
        type=float,
        default=0.0,
        help="Maximum seam-length change for arc-fraction marks (default: keep length)",
    )
    a = p.parse_args()
    result, states = restore(
        read(a.source), read(a.marks), tolerance=a.length_tolerance_mm
    )
    if not all(states.values()):
        raise RuntimeError("The length constraint did not converge on every marked cap")
    encoded = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    with a.output.open("xb") as f:
        f.write(encoded)
