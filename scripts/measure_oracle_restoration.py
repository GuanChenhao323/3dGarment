"""Measure clean-pattern restoration under a fixed point budget with known corruption vectors."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from compare_visible_repairs import require_topology
from score_repair_geometry import samples, score

from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver.variables import VarIndex


def measure(noisy, original, budget):
    if (
        noisy["id"] != original["id"]
        or noisy["messages"][-1] != original["messages"][-1]
    ):
        raise ValueError("Paired records differ in identity or reference intent")
    target = original["messages"][-1]["content"][0]["text"]
    raw, graph, a = text_to_pattern(target, geometry_text=noisy["geometry_text"])
    clean, _, b = text_to_pattern(target, geometry_text=original["geometry_text"])
    if schema_violations(a + b):
        raise ValueError("Reference pattern decode failure")
    require_topology(raw, clean)
    ix = VarIndex(raw, eliminate_mirror=False)
    start, truth = ix.read_full(raw), ix.read_full(clean)
    probe = raw.copy()
    ix.write_full(probe, truth)
    target_error = np.linalg.norm(samples(probe) - samples(clean), axis=1)
    if target_error.max() > 1e-6:
        raise ValueError(
            "Clean boundary cannot be reproduced by corresponding control points"
        )
    delta = truth - start
    lengths = np.linalg.norm(delta, axis=1)
    scale = np.minimum(1, budget / np.maximum(1e-12, lengths))
    clipped = start + scale[:, None] * delta
    ix.write_full(probe, clipped)
    if np.max(np.linalg.norm(ix.read_full(probe) - start, axis=1)) > budget + 1e-8:
        raise ValueError("Restored pattern exceeds the point budget")
    input_points = samples(raw)
    return {
        "id": noisy["id"],
        "budget_mm": budget,
        "point_slots": len(lengths),
        "changed_slots": int(np.sum(lengths > 1e-6)),
        "outside_budget": int(np.sum(lengths > budget + 1e-6)),
        "max_input_offset_mm": float(lengths.max()),
        "raw": score(raw, clean, input_points, graph),
        "clipped_oracle": score(probe, clean, input_points, graph),
        "clean": score(clean, clean, input_points, graph),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("records", "clean", "out"):
        ap.add_argument("--" + key, required=True, type=Path)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--budget-mm", type=float, default=5)
    args = ap.parse_args()
    if (
        not np.isfinite(args.budget_mm)
        or args.budget_mm <= 0
        or not 0 < args.limit <= 500
    ):
        ap.error("Invalid budget or cohort size")
    seen = set()
    with (
        args.records.open() as f,
        args.clean.open() as g,
        args.out.open("x", buffering=1) as out,
    ):
        for a, b in zip(islice(f, args.limit), islice(g, args.limit), strict=True):
            row = measure(json.loads(a), json.loads(b), args.budget_mm)
            if row["id"] in seen:
                raise ValueError("Repeated record")
            seen.add(row["id"])
            print(json.dumps(row), file=out)
    if len(seen) != args.limit:
        raise ValueError("Incomplete validation cohort")


if __name__ == "__main__":
    main()
