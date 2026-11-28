"""Measure injected edge-length changes that satisfy the original sewing declaration."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ablation_grade import SEAM
from paired_panel_prior import lookup, read_pairs
from panel_shape_prior import load_models, proposal
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id

from sewable.check.seamline import seam_line_residual
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.gen.train import target_of


def decode(record):
    pattern, graph, issues = text_to_pattern(
        target_of(record), geometry_text=record["geometry_text"], provenance="harvested"
    )
    if schema_violations(issues):
        raise ValueError(f"Invalid reference on {record['id']}")
    return pattern, graph


def outline(pattern, edges):
    return np.array(
        [pattern.edge(e).point(t) for e in edges for t in (0, 0.25, 0.5, 0.75, 1)]
    )


def repair_outcome(edges, reference, current, fixed, original, observed):
    ideal = outline(reference, edges)
    before = np.linalg.norm(outline(current, edges) - ideal, axis=1)
    after = np.linalg.norm(outline(fixed, edges) - ideal, axis=1)
    length_error = max(abs(x - y) for x, y in zip(observed, original))
    remaining = max(
        abs(fixed.edge(e).length() - length) for e, length in zip(edges, original)
    )
    intact = before <= 1e-6
    return {
        "seams": 1,
        "length_restored_to_3mm": int(length_error > 3 and remaining <= 3),
        "new_length_error_over_3mm": int(length_error <= 3 and remaining > 3),
        "points": len(before),
        "raw_error_sum_mm": float(before.sum()),
        "fixed_error_sum_mm": float(after.sum()),
        "unchanged_points": int(intact.sum()),
        "unchanged_now_over_1mm": int((intact & (after > 1)).sum()),
    }


def measure(
    clean_records, view_records, audited, prior=None, pairs=None, method="attributed"
):
    if len(clean_records) != 500 or list(clean_records) != list(view_records):
        raise ValueError("Frozen input rosters differ")
    counts = defaultdict(Counter)
    garment_counts = {}
    repair_counts = defaultdict(Counter)
    for gid, clean in clean_records.items():
        view = view_records[gid]
        if target_of(clean) != target_of(view):
            raise ValueError(f"Reference changed on {gid}")
        reference, graph = decode(clean)
        current, _ = decode(view)
        if prior is not None:
            geometry = json.loads(view["geometry_text"])
            fitted, _ = lookup(geometry, prior, pairs, method)
            fixed, _ = proposal(current, geometry, fitted)
        per_garment = Counter()
        for seam in graph.constraints:
            if seam.type not in SEAM:
                continue
            a, b = (tuple(seam.args[k]) for k in ("a", "b"))
            row = audited.pop((clean["garment_id"], frozenset((a, b))))
            if row["type"] != seam.type:
                raise ValueError("Source type differs")
            original = [reference.edge(e).length() for e in (a, b)]
            observed = [current.edge(e).length() for e in (a, b)]
            ratio = seam.args.get("r", seam.args.get("r_max"))
            before = seam_line_residual(seam.type, *original, ratio)
            after = seam_line_residual(seam.type, *observed, ratio)
            if abs(before - row["clean_encoded_residual_mm"]) > 1e-6:
                raise ValueError("Decoded sewing lengths differ from frozen arm")
            moved = max(abs(x - y) for x, y in zip(observed, original)) > 3
            stratum = (
                "consistent"
                if max(before, row["native_residual_mm"]) <= 3
                else "preexisting_discrepancy"
            )
            outcome = ("length_changed" if moved else "length_within_3mm") + (
                "/flagged" if after > 3 else "/passes"
            )
            for group in ("all", seam.type):
                counts[(group, stratum)][outcome] += 1
            per_garment[(seam.type, stratum, outcome)] += 1
            if prior is not None:
                metrics = repair_outcome(
                    (a, b), reference, current, fixed, original, observed
                )
                for group in ("all", seam.type):
                    repair_counts[(group, stratum, outcome)].update(metrics)
        garment_counts[gid] = [[*k, n] for k, n in sorted(per_garment.items())]
    if audited:
        raise ValueError("Missing scored declarations")
    result = {
        "counts": {"/".join(k): dict(v) for k, v in sorted(counts.items())},
        "by_garment": garment_counts,
    }
    if prior is not None:
        result["shape_repair"] = {
            "/".join(k): dict(v) for k, v in sorted(repair_counts.items())
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clean", "view", "clean-audit", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument(
        "--shape-method", choices=("attributed", "own"), default="attributed"
    )
    args = parser.parse_args()
    if bool(args.prior) != bool(args.pairs):
        parser.error("--prior and --pairs must be supplied together")
    rows = json.loads(args.clean_audit.read_text())["seams"]
    indexed = {(r["id"], frozenset(map(tuple, r["edges"]))): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Nonunique clean seam")
    result = measure(
        by_id(args.clean, 500),
        by_id(args.view, 500),
        indexed,
        load_models(args.prior)["conditional"] if args.prior else None,
        read_pairs(args.pairs) if args.pairs else None,
        args.shape_method,
    )
    record_json(args.out, result)
    print(json.dumps(result["counts"], sort_keys=True))
