"""Track localization, panel-frame sensitivity and declared seam preservation of shape proposals."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations, residual
from panel_shape_prior import load_models, proposal, restore, topology
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def vertices(raw, clean, candidate, geometry, lookup):
    counts = Counter()
    shift = np.array([50.0, -35.0])
    largest = 0.0
    for panel in geometry["panels"]:
        name = panel["name"]
        a, b, c = (pat.panels[name].vertices for pat in (raw, clean, candidate))
        original = np.linalg.norm(a - b, axis=1)
        final = np.linalg.norm(c - b, axis=1)
        moved = np.linalg.norm(c - a, axis=1) > 1e-6
        dirty = original > 1e-6
        counts.update(
            vertices=len(a),
            changed=int(dirty.sum()),
            moved=int(moved.sum()),
            true_moved=int((moved & dirty).sum()),
            improved=int((moved & (final < original - 1e-6)).sum()),
        )
        model = lookup.get(topology(panel))
        if model is not None:
            recovered = restore({**panel, "verts": a + shift}, model) - shift
            diff = np.linalg.norm(recovered - c, axis=1)
            largest = max(largest, float(diff.max()))
            counts["frame_sensitive_vertices"] += int((diff > 1e-5).sum())
    return {**counts, "frame_peak_mm": largest}


def seam_outcomes(raw, candidate, declarations, trace):
    groups = Counter()
    for item in trace["seams"]:
        group = None
        if item["truth"] == "gather" and item["before_status"] == "pass":
            group = "passing_gather"
        if (
            item["truth"] == "seam_equal"
            and item["injected"]
            and item["before_status"] == "fail"
        ):
            group = "failing_injected_equal"
        if group is None:
            continue
        key = tuple(tuple(side) for side in item["pair"])
        (decl,) = declarations[key]
        lengths = [
            [pat.edge(side).length() for side in key] for pat in (raw, candidate)
        ]
        raw_error, error = [abs(residual(key, row, decl)[1]) for row in lengths]
        # The original checker warns on a reversed gather, then grades its sorted lengths.
        checker_error = raw_error
        if group == "passing_gather":
            checker_error = abs(max(lengths[0]) / float(decl[3]) - min(lengths[0]))
        if item["unit"] != "mm" or abs(checker_error - item["before_value"]) > 1e-5:
            raise ValueError("Independent trace differs from current geometry")
        groups[group + "_total"] += 1
        groups[group + "_raw_directed_pass"] += raw_error <= 1.0 + 1e-7
        groups[group + "_raw_directed_fail"] += raw_error > 3.0 + 1e-7
        groups[group + "_pass"] += error <= 1.0 + 1e-7
        groups[group + "_fail"] += error > 3.0 + 1e-7
        groups[group + "_residual_improved"] += error < raw_error - 0.1
    return dict(groups)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "records", "clean", "trace", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--offset", type=int, default=12)
    ap.add_argument("--limit", type=int, default=488)
    a = ap.parse_args()
    if not (0 <= a.offset < 500 and 0 < a.limit <= 500 - a.offset):
        ap.error("Invalid frozen range")
    methods = load_models(a.model)
    records, clean, traces = by_id(a.records, 500), by_id(a.clean, 500), by_id(a.trace)
    if list(records) != list(clean) or set(records) - set(traces):
        raise ValueError("Unpaired evaluation roster")
    with a.out.open("x", buffering=1) as f:
        for gid in list(records)[a.offset : a.offset + a.limit]:
            r, ref = records[gid], clean[gid]
            truth = r["messages"][-1]["content"][0]["text"]
            if r["messages"][-1] != ref["messages"][-1]:
                raise ValueError("Unequal program declarations")
            raw, oracle, issues = text_to_pattern(
                truth, geometry_text=r["geometry_text"]
            )
            reference, _, other = text_to_pattern(
                truth, geometry_text=ref["geometry_text"]
            )
            if schema_violations(issues + other):
                raise ValueError("Invalid reference")
            geometry = json.loads(r["geometry_text"])
            gt = relations(truth)
            observed = samples(raw)
            out = {"id": gid, "raw": score(raw, reference, observed, oracle)}
            for name, lookup in methods.items():
                p, stats = proposal(raw, geometry, lookup)
                out[name] = {
                    **stats,
                    **score(p, reference, observed, oracle),
                    "vertices": vertices(raw, reference, p, geometry, lookup),
                    "seams": seam_outcomes(raw, p, gt, traces[gid]),
                }
            print(json.dumps(out), file=f)


if __name__ == "__main__":
    main()
