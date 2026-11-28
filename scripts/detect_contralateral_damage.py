"""Detect geometric damage using intrinsic distances between homologous left/right panel outlines."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np


def loop(panel):
    v = np.asarray(panel["verts"], dtype=float)
    n = len(v)
    if n < 3 or len(panel["edges"]) != n:
        return None
    if "ep" in panel:
        endpoints = np.asarray(panel["ep"])
        if endpoints.shape != (n, 2) or not np.array_equal(
            endpoints[:, 1], np.roll(endpoints[:, 0], -1)
        ):
            return None
        order = endpoints[:, 0]
        if sorted(order.tolist()) != list(range(n)):
            return None
        v = v[order]
    return v


def mismatch(a, b):
    """Best cyclic/reflected correspondence under a rigid-frame-invariant distance comparison."""
    n = len(a)
    d1 = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=-1)
    d2 = np.linalg.norm(b[:, None, :] - b[None, :, :], axis=-1)
    vertex = np.arange(n)
    shifts = vertex[:, None]
    permutations = np.vstack(((shifts + vertex) % n, (shifts - vertex) % n))
    costs = np.abs(d2[permutations[:, :, None], permutations[:, None, :]] - d1)
    discrepancy = costs.sum(axis=2) / (n - 1)
    return float(discrepancy.max(axis=1).min())


def panel_pairs(geometry):
    panels = {p["name"]: p for p in geometry["panels"]}
    for name, p in panels.items():
        tokens = name.split("_")
        if tokens.count("left") != 1:
            continue
        tokens[tokens.index("left")] = "right"
        mate = panels.get("_".join(tokens))
        if mate is None:
            continue
        a, b = loop(p), loop(mate)
        if a is None or b is None or len(a) != len(b):
            continue
        key = json.dumps(
            [name, len(a), *[sorted(e[0] for e in q["edges"]) for q in (p, mate)]],
            separators=(",", ":"),
        )
        yield key, a, b


def fit(args):
    with args.validation.open() as f:
        held = {row["design_id"] for row in map(json.loads, islice(f, 500))}
    values = defaultdict(list)
    designs = set()
    with args.train.open() as source:
        for row in map(json.loads, islice(source, args.limit)):
            design = row["design_id"]
            if (
                row["split"] != "train"
                or row["meta"].get("perturb_geometry")
                or design in held
            ):
                raise ValueError(
                    "Panel calibration requires clean training designs disjoint from validation"
                )
            if "__default_body__" not in row["id"] or design in designs:
                continue
            designs.add(design)
            for key, a, b in panel_pairs(json.loads(row["geometry_text"])):
                if len(values[key]) < 512:
                    values[key].append(mismatch(a, b))
    if not designs:
        raise ValueError("No distinct training designs")
    table = {
        k: {
            "n": len(v),
            "threshold_mm": max(1.0, float(np.quantile(v, 0.99, method="higher"))),
        }
        for k, v in values.items()
        if len(v) >= 32
    }
    return {
        "training_designs": len(designs),
        "training_row_limit": args.limit,
        "groups": table,
    }


def evaluate(args):
    table = json.loads(args.bands.read_text())["groups"]
    if not table:
        raise ValueError("Empty contralateral calibration")
    out = []
    with args.records.open() as f:
        for row in map(json.loads, islice(f, args.offset, args.offset + args.limit)):
            observations = []
            for key, a, b in panel_pairs(json.loads(row["geometry_text"])):
                value = mismatch(a, b)
                threshold = table.get(key, {}).get("threshold_mm")
                observations.append(
                    {"key": key, "score_mm": value, "threshold_mm": threshold}
                )
            out.append(
                {
                    "id": row["id"],
                    "pairs": observations,
                    "fixed": any(x["score_mm"] > 1 + 1e-8 for x in observations),
                    "calibrated": any(
                        x["threshold_mm"] is not None
                        and x["score_mm"] > x["threshold_mm"] + 1e-8
                        for x in observations
                    ),
                }
            )
    if len(out) != args.limit or len({r["id"] for r in out}) != args.limit:
        raise ValueError("Incomplete validation selection")
    return {
        "calibration_sha256": hashlib.sha256(args.bands.read_bytes()).hexdigest(),
        "cases": out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    train, ev = sub.add_parser("fit"), sub.add_parser("evaluate")
    for s, keys in (
        (train, ("train", "validation", "out")),
        (ev, ("bands", "records", "out")),
    ):
        for key in keys:
            s.add_argument("--" + key, type=Path, required=True)
    train.add_argument("--limit", type=int, default=16000)
    ev.add_argument("--offset", type=int, default=12)
    ev.add_argument("--limit", type=int, default=488)
    args = p.parse_args()
    if args.limit < 1 or (
        args.action == "evaluate"
        and (args.offset < 0 or args.offset + args.limit > 500)
    ):
        p.error("Invalid record range")
    result = fit(args) if args.action == "fit" else evaluate(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
