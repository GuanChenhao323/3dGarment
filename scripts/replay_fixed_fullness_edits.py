"""Replay equal short-edge and fullness requests through bounded native drafting controls."""

import argparse
import copy
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from prepare_recovered_drapes import record_json
from replay_native_gather_edits import declared, distances, node, topology
from run_paired_drape import ROUTED_EDIT_METHODS
from scipy.optimize import least_squares
from score_repair_geometry import samples

from sewable.core.pattern import load_garmentcode
from sewable.harvest.reinstantiate import _walk, harvest_design

DRAFT_ERRORS = (
    ArithmeticError,
    AssertionError,
    IndexError,
    KeyError,
    RuntimeError,
    TypeError,
    ValueError,
)


def controls(design, body):
    for path, v in _walk(design):
        leaf = node(design, path)
        if isinstance(leaf, dict) and leaf.get("type") == "float":
            lo, hi = leaf["range"]
            if lo < hi and lo <= v <= hi:
                span = 0.1 * (hi - lo)
                yield (
                    ("design", *path),
                    (v, span, max(-1, (lo - v) / span), min(1, (hi - v) / span)),
                )
    for name, v in body.items():
        if not name.startswith("_") and type(v) in (float, int) and v > 0:
            yield ("body", name), (v, 0.15 * v, -1, 1)


def outlines(a, b, sizes):
    start = 0
    local = []
    for n in sizes:
        x, y = a[start : start + n], b[start : start + n]
        x, y = x - x.mean(axis=0), y - y.mean(axis=0)
        u, _, vt = np.linalg.svd(x.T @ y)
        u[:, -1] *= np.sign(np.linalg.det(u @ vt))
        local.extend(np.linalg.norm(x @ u @ vt - y, axis=1))
        start += n
    if start != len(a) or a.shape != b.shape:
        raise ValueError("Panel samples do not correspond")
    return {
        **distances(a, b),
        "rigid_aligned_panel_mae_mm": float(np.mean(local)),
        "rigid_aligned_panel_max_mm": float(np.max(local)),
    }


def seam_program(graph):
    seams = {}
    for c in graph.constraints:
        if c.provenance != "harvested" or c.type not in (
            "gather",
            "ease",
            "seam_equal",
        ):
            continue
        ends = tuple(tuple(c.args[k]) for k in ("a", "b"))
        key = tuple(sorted(ends))
        relation = (c.type, ends[0] if c.type != "seam_equal" else None)
        seams.setdefault(key, []).append((relation, c.args.get("r")))
    return seams


def seam_changes(before, after):
    changed, ratios = 0, []
    for pair in before.keys() | after.keys():
        a, b = before.get(pair, []), after.get(pair, [])
        if len(a) != 1 or len(b) != 1 or a[0][0] != b[0][0]:
            changed += 1
        elif a[0][1] is not None and b[0][1] is not None:
            ratios.append(abs(a[0][1] - b[0][1]))
    return {
        "ambiguous_or_changed_type_direction": changed,
        "gather_factors_changed_gt_1e-5": sum(x > 1e-5 for x in ratios),
        "largest_factor_change": max(ratios, default=0.0),
    }


def case(gid, study, dataset):
    batch, shape, sid = gid.split("__")
    root = dataset / batch / shape / sid
    files = [
        root / (sid + suffix)
        for suffix in (
            "_specification.json",
            "_design_params.yaml",
            "_body_measurements.yaml",
        )
    ]
    spec, dp, bp = files
    design = yaml.safe_load(dp.read_text())["design"]
    body = BodyParameters(str(bp))
    knobs = dict(controls(design, yaml.safe_load(bp.read_text())["body"]))
    ref = load_garmentcode(spec)
    signature = topology(ref)
    target = json.loads((study / sid / "reference_5" / "export.json").read_text())
    if target["id"] != gid or target["delta_mm"] != 5:
        raise ValueError("Unexpected reference request")
    short, long = map(tuple, (target["short"], target["long"]))
    start = target["input_short_mm"]
    outcome = {
        "id": gid,
        "request": target,
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "search": {},
        "solutions": [],
    }

    def draft(paths, x):
        d, b = copy.deepcopy(design), copy.deepcopy(body)
        for path, u in zip(paths, x, strict=True):
            val, scale, _, _ = knobs[path]
            v = float(val + scale * u)
            if path[0] == "body":
                b.params[path[1]] = v
            else:
                node(d, path[1:])["v"] = v
        if any(k[0] == "body" for k in paths):
            b.eval_dependencies()
        p, g = harvest_design(d, b, name=sid, fill_uncovered=False)
        if topology(p) != signature:
            raise ValueError("Panel edge identity or connectivity changed")
        r = declared(g, short, long)
        if r is None:
            raise ValueError("Directed native gather was lost")
        return p, g, r

    try:
        initial, g0, r0 = draft((), [])
    except DRAFT_ERRORS as err:
        return {**outcome, "unavailable": str(err)}
    replay = distances(samples(ref), samples(initial))
    outcome.update(replay=replay, factor=r0)
    if replay["max_mm"] > 1e-4 or abs(r0 - target["factor"]) > 0.001:
        return {**outcome, "unavailable": "Source replay or factor differs"}
    original = seam_program(g0)
    sizes = [4 * len(ref.panels[n].edges) for n in sorted(ref.panels)]
    baseline = np.array([initial.edge(short).length(), 0.0])
    exported = {}
    for method in ROUTED_EDIT_METHODS:
        pair = []
        for delta in (0, 5):
            directory = study / sid / f"{method}_{delta}"
            m = json.loads((directory / "export.json").read_text())
            if m["delta_mm"] != delta or any(
                m[k] != target[k]
                for k in ("id", "short", "long", "factor", "input_short_mm", "stitch")
            ):
                raise ValueError("Unmatched exported request")
            p = load_garmentcode(directory / (sid + "_specification.json"))
            if topology(p) != signature:
                raise ValueError("Unmatched exported topology")
            pair.append(samples(p))
        exported[method] = pair

    def observe(paths, x):
        p, _, r = draft(paths, x)
        return np.array([p.edge(short).length(), (r - r0) * start])

    directions, counts = {}, Counter()
    for k, (_, _, lo, hi) in knobs.items():
        h = 0.02 if hi >= 0.02 else -0.02
        try:
            col = (observe([k], [h]) - baseline) / h
        except DRAFT_ERRORS:
            counts["invalid_probe"] += 1
            continue
        if np.linalg.norm(col) > 0.05:
            directions[k] = col
    outcome["directions_mm_per_normalized_unit"] = {
        ".".join(k): v.tolist() for k, v in directions.items()
    }
    goals = [np.array([start + d, 0.0]) for d in (0, 5)]
    paths = []
    # Try every active single, then at most two feasible, well-conditioned pairs per family.
    for k, v in directions.items():
        if abs(v[0]) > 0.05:
            paths.append((k,))
    families = {}
    for keys in combinations(directions, 2):
        j = np.column_stack([directions[k] for k in keys])
        if np.linalg.cond(j) > 1000:
            continue
        estimates = [np.linalg.solve(j, goal - baseline) for goal in goals]
        if any(
            not knobs[k][2] - 0.05 <= u <= knobs[k][3] + 0.05
            for x in estimates
            for k, u in zip(keys, x, strict=True)
        ):
            continue
        family = tuple(sorted(k[0] for k in keys))
        families.setdefault(family, []).append(
            (max(np.linalg.norm(x) for x in estimates), keys)
        )
    for group in sorted(families):
        paths.extend(keys for _, keys in sorted(families[group])[:2])

    variants = {}
    for keys in paths:
        label = " + ".join(".".join(k) for k in keys)
        bounds = np.array([knobs[k][2:] for k in keys]).T
        linear = np.column_stack([directions[k] for k in keys])
        try:
            drafts = []
            for goal in goals:
                x = np.clip(
                    np.linalg.lstsq(linear, goal - baseline, rcond=None)[0], *bounds
                )

                def residual(v, keys=keys, goal=goal):
                    return observe(keys, v) - goal

                def jac(v, residual=residual, bounds=bounds):
                    f = residual(v)
                    cols = []
                    for i in range(len(v)):
                        h = 0.0001 if v[i] + 0.0001 <= bounds[1, i] else -0.0001
                        y = v.copy()
                        y[i] += h
                        cols.append((residual(y) - f) / h)
                    return np.column_stack(cols)

                fit = least_squares(
                    residual,
                    x,
                    bounds=bounds,
                    jac=jac,
                    max_nfev=15,
                    ftol=1e-11,
                    xtol=1e-11,
                    gtol=1e-10,
                )
                x = fit.x
                p, g, r = draft(keys, x)
                if abs(p.edge(short).length() - goal[0]) > 0.001 or abs(r - r0) > 1e-5:
                    raise ValueError("Target or original factor missed")
                drafts.append((p, g, r, x.tolist()))
            a, b = [samples(q[0]) for q in drafts]
            u, v = (q[0].edge(long).length() for q in drafts)
            variants[label] = b
            outcome["solutions"].append(
                {
                    "controls": label,
                    "normalized_controls": [q[3] for q in drafts],
                    "short_lengths_mm": [q[0].edge(short).length() for q in drafts],
                    "factors": [q[2] for q in drafts],
                    "partner_response_error_mm": abs((v - u) / r0 - 5),
                    "other_seams_at_5": seam_changes(
                        original, seam_program(drafts[1][1])
                    ),
                    "errors": {
                        m: {
                            "final": outlines(v5, b, sizes),
                            "response": distances(v5 - v0, b - a),
                        }
                        for m, (v0, v5) in exported.items()
                    },
                }
            )
            counts["matched"] += 1
        except DRAFT_ERRORS as err:
            counts["failed"] += 1
            outcome["search"][label] = str(err)
    outcome["status"] = dict(counts)
    outcome["paired_outlines"] = [
        {"controls": [a, b], **outlines(variants[a], variants[b], sizes)}
        for a, b in combinations(variants, 2)
    ]
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("study", "dataset", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ids = (args.study / "ids.txt").read_text().splitlines()
    selected = json.loads((args.study / "selection.json").read_text())["selected"]
    if ids != [g.split(":")[0] for g in selected] or len(set(ids)) != len(ids):
        raise ValueError("Unmatched input roster")
    for gid in ids:
        path = args.out / (gid.split("__")[-1] + ".json")
        if path.exists():
            if json.loads(path.read_text())["id"] != gid:
                raise ValueError("Stale output")
            continue
        row = case(gid, args.study, args.dataset)
        record_json(path, row)
        print(gid, row.get("unavailable", row.get("status")), flush=True)
