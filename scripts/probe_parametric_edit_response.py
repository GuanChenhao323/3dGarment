"""Replay released NeuralTailor parameters and measure edit responses at stitched edges."""

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from compare_visible_repairs import require_topology
from pygarment.pattern.core import ParametrizedPattern
from scipy.optimize import brentq
from score_repair_geometry import samples

from sewable.core.pattern import load_garmentcode


def geometry(program):
    return load_garmentcode(program.spec, derive_flip=False)


def short_first(pattern):
    pairs = []
    for s in pattern.stitches:
        pairs.append(sorted((s.a, s.b), key=lambda e: (pattern.edge(e).length(), e)))
    return pairs


def edge_lengths(pattern, pairs):
    return np.array(
        [[pattern.edge(s).length(), pattern.edge(t).length()] for s, t in pairs]
    )


def replay(source, values):
    p = copy.deepcopy(source)
    p.apply_param_list(values)
    return geometry(p)


def eligible_parameters(source):
    offset = 0
    for name in source.spec["parameter_order"]:
        spec = source.parameters[name]
        value = spec["value"]
        if isinstance(value, list):
            offset += len(value)
            continue
        lo, hi = spec["range"]
        if not lo <= value <= hi or hi <= lo:
            raise ValueError("Invalid published parameter range")
        step = (hi - lo) * (0.05 if value <= (lo + hi) / 2 else -0.05)
        yield name, offset, step
        offset += 1


def match_length(source, values, pos, step, short, target):
    def at(fraction):
        vals = values.copy()
        vals[pos] += fraction * step
        return replay(source, vals)

    fraction = brentq(lambda t: at(t).edge(short).length() - target, 0, 1, xtol=1e-10)
    return at(fraction)


def evaluate(path):
    source = ParametrizedPattern(str(path))
    base = geometry(source)
    values = source.param_values_list()
    base_xy = samples(base)
    reset = replay(source, values)
    require_topology(base, reset)
    zero_error = float(np.linalg.norm(samples(reset) - base_xy, axis=1).max())
    if zero_error > 1e-5:
        raise ValueError(f"Zero intervention changed a boundary by {zero_error} mm")
    pairs = short_first(base)
    original = edge_lengths(base, pairs)
    changes = {}
    candidates = defaultdict(list)
    responses, collisions = [], []
    for name, pos, step in eligible_parameters(source):
        changes[name] = pos, step
        revised = values.copy()
        revised[pos] += step
        edited = replay(source, revised)
        require_topology(base, edited)
        delta = edge_lengths(edited, pairs) - original
        for i, (ds, dp) in enumerate(delta):
            if abs(ds) < 1:
                continue
            ratio = original[i, 1] / original[i, 0]
            responses.append(
                {
                    "parameter": name,
                    "seam": i,
                    "short_delta_mm": ds,
                    "partner_delta_mm": dp,
                    "input_ratio": ratio,
                }
            )
            if abs(ds) >= 3:
                candidates[i, int(np.sign(ds))].append(name)

    for (i, sign), names in candidates.items():
        if len(names) < 2:
            continue
        short, partner = pairs[i]
        target = original[i, 0] + sign * 3.0
        matched = {}
        for name in names:
            pos, step = changes[name]

            pat = match_length(source, values, pos, step, short, target)
            require_topology(base, pat)
            if abs(pat.edge(short).length() - target) > 1e-5:
                raise ValueError("Mismatched intervention targets")
            matched[name] = pat
        for a, b in combinations(names, 2):
            p, q = matched[a], matched[b]
            boundary = np.linalg.norm(samples(p) - samples(q), axis=1)
            collisions.append(
                {
                    "seam": i,
                    "short": short,
                    "partner": partner,
                    "target_mm": target,
                    "delta_mm": sign * 3,
                    "parameters": [a, b],
                    "partner_separation_mm": abs(
                        p.edge(partner).length() - q.edge(partner).length()
                    ),
                    "boundary_mae_separation_mm": float(boundary.mean()),
                    "boundary_max_separation_mm": float(boundary.max()),
                }
            )
    return {
        "seams": len(pairs),
        "parameters": len(changes),
        "reset_error_mm": zero_error,
        "responses": responses,
        "collisions": collisions,
    }


def summarize(rows):
    good = [r for r in rows if "error" not in r]
    errors = {"unchanged": [], "unit": [], "ratio": []}
    for r in good:
        observed = r["responses"]
        if not observed:
            continue
        short = np.array([v["short_delta_mm"] for v in observed])
        partner = np.array([v["partner_delta_mm"] for v in observed])
        ratios = np.array([v["input_ratio"] for v in observed])
        for name, prediction in (
            ("unchanged", 0),
            ("unit", short),
            ("ratio", short * ratios),
        ):
            errors[name].append(float(np.abs(prediction - partner).mean()))
    return {
        "designs": len(rows),
        "replayed": len(good),
        "designs_with_measured_responses": len(errors["unit"]),
        "responses": sum(len(r["responses"]) for r in good),
        "matched_intervention_pairs": sum(len(r["collisions"]) for r in good),
        "designs_with_matches": sum(bool(r["collisions"]) for r in good),
        "designs_with_boundary_mae_separation_over_1mm": sum(
            any(c["boundary_mae_separation_mm"] > 1 for c in r["collisions"])
            for r in good
        ),
        "designs_with_partner_separation_over_1mm": sum(
            any(c["partner_separation_mm"] > 1 for c in r["collisions"]) for r in good
        ),
        "design_weighted_partner_mae_mm": {
            k: float(np.mean(v)) if v else None for k, v in errors.items()
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-family", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    args = ap.parse_args()
    if args.per_family < 1 or args.offset < 0:
        ap.error("Invalid roster bounds")
    rows = []
    for family in sorted(p for p in args.test_root.iterdir() if p.is_dir()):

        def rank(p):
            return hashlib.sha256(
                f"external-edit-v1/{p.parent.name}/{p.name}".encode()
            ).digest()

        designs = sorted((p for p in family.iterdir() if p.is_dir()), key=rank)
        selected = designs[args.offset : args.offset + args.per_family]
        if len(selected) != args.per_family:
            raise ValueError("Incomplete family roster")
        for design in selected:
            row = {"family": family.name, "design": design.name}
            try:
                row.update(evaluate(design / "specification.json"))
            except (
                OSError,
                RuntimeError,
                ArithmeticError,
                KeyError,
                ValueError,
                TypeError,
                IndexError,
            ) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    with args.out.open("x") as stream:
        json.dump(
            {
                "offset": args.offset,
                "per_family": args.per_family,
                "designs": rows,
                "summary": summarize(rows),
            },
            stream,
        )


if __name__ == "__main__":
    main()
