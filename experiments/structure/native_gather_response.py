"""Finite differences on native GarmentCode calls, with matched draft topology."""

import copy
import io
import math
import pickle
import warnings
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from unittest.mock import patch

import numpy as np
from assets.bodies.body_params import BodyParameters
from pygarment.garmentcode import operators

from sewable.harvest.reinstantiate import _walk, harvest_design

STEPS = (0.005, 0.0025)
LIMITS = (1, 3, 10)


@contextmanager
def tangent_cache(enabled):
    original = operators.minimize
    memo = {}

    def wrapped(f, *args, **kwargs):
        if f is not operators._bend_extend_2_tangent:
            return original(f, *args, **kwargs)
        key = pickle.dumps((args, kwargs), protocol=5)
        if key not in memo:
            memo[key] = original(f, *args, **kwargs)
        return copy.deepcopy(memo[key])

    with patch.object(operators, "minimize", wrapped if enabled else original):
        yield


def structure(p):
    return (
        sorted((k, tuple(e.kind for e in v.edges)) for k, v in p.panels.items()),
        sorted((s.a, s.b, s.flip) for s in p.stitches),
    )


def gathers(g):
    return {
        (tuple(c.args["a"]), tuple(c.args["b"])): float(c.args["r"])
        for c in g.constraints
        if c.type == "gather"
    }


def draft(design, body, name):
    b = BodyParameters.__new__(BodyParameters)
    b.params = {}
    b.load_from_dict(copy.deepcopy(body))
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        p, g = harvest_design(copy.deepcopy(design), b, name=name, fill_uncovered=False)
    return structure(p), gathers(g)


def leaf(design, path):
    for k in path:
        design = design[k]
    return design


def controls(design, tracked):
    for path, x in sorted(_walk(design)):
        if not path:
            continue
        name = ".".join(path)
        if not (
            path[-1].endswith("ruffle")
            or path[-1] == "rise"
            or name in tracked
            or name
            in (
                "waistband.waist",
                "waistband.width",
                "pants.width",
                "shirt.width",
                "shirt.flare",
                "left.shirt.width",
                "left.shirt.flare",
            )
        ):
            continue
        spec = leaf(design, path)
        bounds = spec.get("range", []) if isinstance(spec, dict) else []
        h = 0
        if (
            isinstance(spec, dict)
            and spec.get("type") == "float"
            and type(x) in (int, float)
            and isinstance(bounds, list)
            and len(bounds) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in bounds)
        ):
            a, b = bounds
            if a <= x <= b and a < b:
                h = (b - a) if x - a <= b - x else (a - b)
        yield path, h


def experiment(p, g, name, seams, cache=True, limit=None):
    design = p.meta["design"]
    body = p.meta["body"]
    topo = structure(p)
    truth = gathers(g)
    keys = [(tuple(v["donor"]), tuple(v["receiver"])) for v in seams]
    receiver = np.asarray([v["length"] for v in seams])
    tracked = {a for s in seams for a in s["params"]}
    runs = {}
    with tangent_cache(cache):
        try:
            original, ratios = draft(design, body, name)
        except (
            ArithmeticError,
            ValueError,
            AssertionError,
            RuntimeError,
            IndexError,
        ) as e:
            return "base_" + type(e).__name__, runs
        if original != topo:
            return "layout", runs
        if truth.keys() != ratios.keys() or any(
            abs(ratios[k] - v) > 1e-8 for k, v in truth.items()
        ):
            return "declaration", runs
        for path, h in controls(design, tracked):
            if limit is not None and len(runs) >= limit:
                break
            tag = ".".join(path)
            if not h:
                runs[tag] = {"status": "excluded"}
                continue
            columns = []
            status = []
            for step in STEPS:
                changed = copy.deepcopy(design)
                leaf(changed, path)["v"] += step * h
                try:
                    layout, vals = draft(changed, body, name)
                except (
                    ArithmeticError,
                    ValueError,
                    AssertionError,
                    RuntimeError,
                    IndexError,
                ) as e:
                    status.append("invalid_" + type(e).__name__)
                    continue
                if layout != topo:
                    status.append("topology")
                    continue
                if not all(k in vals for k in keys):
                    status.append("role")
                    continue
                z = (
                    receiver
                    * np.log([vals[k] / ratios[k] for k in keys])
                    / (step * math.copysign(1, h))
                )
                if not np.isfinite(z).all():
                    raise ValueError("Nonfinite response")
                columns.append(z.tolist())
                status.append("ok")
            outcome = next((s for s in status if s != "ok"), "ok")
            if outcome == "ok":
                a, b = np.asarray(columns)
                if np.max(abs(a - b)) > 2 + 0.05 * np.max(np.abs(columns)):
                    outcome = "unstable"
            runs[tag] = {"status": outcome, "attempts": status, "columns": columns}
    return "ok", runs


def stats(seams, runs):
    n = len(seams)
    bundles = [s["bundle"] for s in seams]
    good = {k: v for k, v in runs.items() if v["status"] == "ok"}
    out = {
        "seams": n,
        "bundles": len(set(bundles)),
        "calls": len({s["call"] for s in seams}),
        "controls": len(runs),
        "stable": len(good),
    }
    counts = Counter(
        "invalid" if r["status"].startswith("invalid_") else r["status"]
        for r in runs.values()
    )
    for k in ("excluded", "topology", "role", "invalid", "unstable"):
        out[k] = counts[k]
    if sum(counts.values()) != sum(
        out[k]
        for k in ("excluded", "topology", "role", "invalid", "unstable", "stable")
    ):
        raise ValueError("Unknown status")
    detail = {}
    reach = []
    for i, label in enumerate(("large", "small")):
        a = np.asarray([v["columns"][i] for v in good.values()]).reshape(-1, n)
        sv = np.linalg.svd(a, compute_uv=False)
        detail[label] = sv.tolist()
        out.update({label + str(limit): int(sum(sv > limit)) for limit in LIMITS})
        reach.append(abs(a) > 3)
    both = reach[0] & reach[1]
    out["respond"] = int(both.any(0).sum())
    out["ruffle"] = (
        int(both[[k.endswith("ruffle") for k in good]].any(0).sum()) if good else 0
    )
    out["multiple"] = sum(
        len({j for j, on in zip(bundles, row, strict=True) if on}) >= 2 for row in both
    )
    out["unnamed"] = sum(not s["params"] for s in seams)
    out["found_unnamed"] = sum(
        int(z) for z, s in zip(both.any(0), seams, strict=True) if not s["params"]
    )
    out["complete"] = int(out["respond"] == n)
    out["compressed"] = int(
        out["complete"] and max(out["large3"], out["small3"]) < out["bundles"]
    )
    return out, detail
