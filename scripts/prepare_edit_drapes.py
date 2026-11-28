"""Export paired edits in the first twelve hash-ranked designs with a feasible clean reference edit."""

import argparse
import hashlib
import json
from pathlib import Path

from compare_visible_repairs import pair
from edit_localized_patterns import edit, evaluate
from export_repair_spec import native_edges
from native_stitch_indices import load_indexed_native
from panel_shape_prior import load_models
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "clean", "predictions", "chains", "dataset", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--shape-prior", type=Path)
    args = ap.parse_args()
    shape = load_models(args.shape_prior)["conditional"] if args.shape_prior else None
    records, clean = by_id(args.records, 500), by_id(args.clean, 500)
    preds = by_id(args.predictions)
    chains = {
        rule: by_id(args.chains / f"chain_{rule}.jsonl") for rule in ("model", "length")
    }
    ids = list(chains["model"])
    if (
        len(ids) != 324
        or ids != list(chains["length"])
        or list(records) != list(clean)
        or set(preds) != set(records)
    ):
        raise ValueError("Incompatible frozen cohorts")
    args.out.mkdir(parents=True, exist_ok=True)
    selected, screened = [], []
    for gid in sorted(
        ids,
        key=lambda k: hashlib.sha256(("draped-gather-edit-v1/" + k).encode()).digest(),
    ):
        ref = chains["model"][gid]
        rec = clean[gid]
        target = rec["messages"][-1]["content"][0]["text"]
        p, g, issues = text_to_pattern(target, geometry_text=rec["geometry_text"])
        if schema_violations(issues):
            raise ValueError("Invalid clean reference")
        trial, _ = edit(p, g, g, ref, p)
        screened.append({"id": gid, "reference_edit_passes": trial["propagated"]})
        if trial["propagated"]:
            selected.append(gid)
        if len(selected) == 12:
            break
    if len(selected) != 12:
        raise ValueError("Fewer than twelve eligible designs")
    manifest = {"population": len(ids), "screened": screened, "selected": selected}
    if args.shape_prior:
        manifest["shape_prior_sha256"] = hashlib.sha256(args.shape_prior.read_bytes()).hexdigest()
    record_json(args.out / "selection.json", manifest)
    for gid in selected:
        stable_id = gid.split(":")[0]
        batch, body, sid = stable_id.split("__")
        filename = f"{sid}_specification.json"
        native = json.loads((args.dataset / batch / body / sid / filename).read_text())
        _, indexed = load_indexed_native(native)
        ref = chains["model"][gid]
        key = pair(ref["long"], ref["short"])
        matches = [
            i for i, s in indexed.items() if pair(s.a, s.b) == key
        ]
        if len(matches) != 1:
            raise ValueError("Edited seam has no unique native stitch")
        for rule, rows in chains.items():
            if any(
                ref[k] != rows[gid][k]
                for k in ("long", "short", "ratio", "input_short_mm")
            ):
                raise ValueError("Unequal edit requests")
            deployed = {}
            outcome = evaluate(
                records[gid], clean[gid], preds[gid]["text"], rows[gid], rule, deployed,
                shape_lookup=shape,
            )
            if not outcome["clean_edit"]["propagated"]:
                raise ValueError("Clean edit no longer reproduces")
            for method, trials in deployed.items():
                if method == "reference" and rule != "model":
                    continue
                label = "reference" if method == "reference" else f"{rule}_{method}"
                arm = outcome["arms"].get(method, {})
                trial = (
                    outcome["clean_edit"]
                    if method == "reference"
                    else arm.get("edit", {})
                )
                for delta, pattern in trials.items():
                    path = args.out / sid / f"{label}_{delta}"
                    path.mkdir(parents=True, exist_ok=True)
                    spec, err = native_edges(native, pattern)
                    record_json(path / filename, spec)
                    record_json(
                        path / "export.json",
                        {
                            "id": stable_id,
                            "method": label,
                            "delta_mm": delta,
                            "stitch": matches[0],
                            "roundtrip_max_mm": err,
                            "factor": ref["ratio"],
                            "short": ref["short"],
                            "long": ref["long"],
                            "input_short_mm": ref["input_short_mm"],
                            "edit_accepted": trial.get(str(delta), {}).get(
                                "accepted", False
                            ),
                            "propagated": trial.get("propagated", False),
                            "repair_then_edit": arm.get("repair_then_edit"),
                        },
                    )
    roster = "".join(g.split(":")[0] + "\n" for g in selected)
    path = args.out / "ids.txt"
    if path.exists() and path.read_text() != roster:
        raise ValueError("Stored roster differs")
    if not path.exists():
        with path.open("x") as f:
            f.write(roster)


if __name__ == "__main__":
    main()
