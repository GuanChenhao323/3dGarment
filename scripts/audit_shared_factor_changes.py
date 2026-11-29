"""Measure each factor intervention against the unchanged construction program."""

import argparse
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from prepare_recovered_drapes import record_json

from sewable.gen.schema import schema_violations, text_to_pattern


def audit(rows, traces):
    results = []
    for row in traces:
        clean = rows[row["id"]]
        truth = clean["messages"][-1]["content"][0]["text"]
        labels = relations(truth)
        pattern, _, issues = text_to_pattern(
            truth, geometry_text=clean["geometry_text"]
        )
        if (
            schema_violations(issues)
            or clean["meta"].get("perturb_geometry")
            or clean["split"] != "val"
        ):
            raise ValueError("Expected clean validation reference")
        seen = set()
        for sides, old, (new, peers, votes) in row["changes"]:
            a, b = map(tuple, sides)
            key = pair(a, b)
            if key in seen:
                raise ValueError("Duplicate factor intervention")
            seen.add(key)
            cs = labels.get(key, [])
            item = {
                "id": row["id"],
                "sides": sides,
                "old": old,
                "new": new,
                "peers": peers,
                "votes": votes,
            }
            if len(cs) == 1 and cs[0][0] == "gather" and tuple(cs[0][1]) == a:
                ref = cs[0][3]
                la, lb = pattern.edge(a).length(), pattern.edge(b).length()
                item.update(
                    reference=ref,
                    reference_residual_mm=abs(la / ref - lb),
                    program_error_mm=[abs(la / x - la / ref) for x in (old, new)],
                    geometry_error_mm=[abs(la / x - lb) for x in (old, new)],
                )
            results.append(item)
    summary = {"changed": len(results), "garments": len(traces)}
    matched = [r for r in results if "reference" in r]
    summary["directed_matches"] = len(matched)
    for name in ("program_error_mm", "geometry_error_mm"):
        if matched:
            before, after = np.array([r[name] for r in matched]).T
            summary[name] = {
                "mean_before": float(before.mean()),
                "mean_after": float(after.mean()),
                "gains_at_3mm": int(np.sum((before > 3) & (after <= 3))),
                "losses_at_3mm": int(np.sum((before <= 3) & (after > 3))),
            }
    return {"summary": summary, "changes": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clean", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("traces", nargs="+", type=Path)
    args = p.parse_args()
    inputs = {f: json.loads(f.read_text()) for f in args.traces}
    roster = {r["id"] for traces in inputs.values() for r in traces}
    rows = selected_rows(args.clean, None, roster) if roster else {}
    if len({f.stem for f in inputs}) != len(inputs):
        raise ValueError("Expected unique trace names")
    for path, traces in inputs.items():
        source = path.with_name(path.stem.removesuffix("_changes") + "_input.json")
        vocab = json.loads(source.read_text())["vocab"]
        if any(rows[r["id"]]["meta"].get("vocab", "sgsl-1") != vocab for r in traces):
            raise ValueError(
                "Clean reference encoding differs from the intervention view"
            )
    record_json(args.out, {f.stem: audit(rows, traces) for f, traces in inputs.items()})


if __name__ == "__main__":
    main()
