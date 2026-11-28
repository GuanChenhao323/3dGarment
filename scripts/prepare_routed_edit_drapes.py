"""Export the same gather edits on every new post-pilot success with an editable clean reference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import training_bands
from compare_visible_repairs import full_prediction, pair
from edit_localized_patterns import edit
from export_repair_spec import native_edges
from native_stitch_indices import load_indexed_native
from paired_panel_prior import lookup, read_pairs
from panel_shape_prior import load_models, topology
from prepare_recovered_drapes import record_json
from repair_with_seam_evidence import repair
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def run(a):
    rows, chains = by_id(a.routed_edits), by_id(a.chain)
    records, clean = by_id(a.sparse, 500), by_id(a.clean, 500)
    preds = by_id(a.predictions)
    repairs = {
        rule: by_id(getattr(a, rule + "_repairs")) for rule in ("model", "length")
    }
    ids = [gid for gid in list(clean)[12:] if gid in chains]
    if (
        len(ids) != 315
        or len(chains) != 324
        or list(rows) != ids
        or list(clean) != list(records)
        or set(clean) != set(preds)
        or any(list(t) != list(clean)[12:] for t in repairs.values())
    ):
        raise ValueError("Inconsistent post-pilot roster")
    gained = [
        gid
        for gid, r in rows.items()
        if r["paired_repair"]["partner"] and not r["paired_repair"]["original"]
    ]
    selected = [
        gid
        for gid in gained
        if rows[gid].get("clean_editable")
        and rows[gid]["edits"]["partner"]["propagated"]
    ]
    manifest = {"population": len(ids), "paired_repair_gains": gained}
    if a.replication_exclude:
        excluded = {
            gid
            for path in a.replication_exclude
            for gid in path.read_text().splitlines()
        }
        if not excluded <= {gid.split(":")[0] for gid in chains}:
            raise ValueError("Excluded ID outside the gather population")
        remaining = [gid for gid in ids if gid.split(":")[0] not in excluded]
        seed = "native-edit-response-replication-v1/"
        conditional = None
        if a.regular_receivers:
            supported = set(json.loads(a.regular_receivers.read_text())["supported"])
            conditional = [
                gid
                for gid in remaining
                if any(
                    p["name"] == chains[gid]["short"][0] and topology(p) in supported
                    for p in json.loads(records[gid]["geometry_text"])["panels"]
                )
            ]
            seed = "regular-receiver-confirmation-v1/"
        selected, screened = [], []
        for gid in sorted(
            remaining if conditional is None else conditional,
            key=lambda g: hashlib.sha256((seed + g).encode()).digest(),
        ):
            rec = clean[gid]
            p, g, issues = text_to_pattern(
                rec["messages"][-1]["content"][0]["text"],
                geometry_text=rec["geometry_text"],
            )
            if schema_violations(issues):
                raise ValueError("Invalid clean reference")
            trial, _ = edit(p, g, g, chains[gid], p)
            screened.append({"id": gid, "reference_edit_passes": trial["propagated"]})
            if trial["propagated"]:
                selected.append(gid)
            if conditional is None and len(selected) == 12:
                break
        if conditional is None and len(selected) != 12:
            raise ValueError("Fewer than twelve disjoint eligible designs")
        manifest = {
            "population": len(ids),
            "excluded": sorted(excluded),
            "selection_rule": seed,
            "screened": screened,
            "remaining": len(remaining),
            **(
                {
                    "eligible_by_input": conditional,
                    "regular_prior_sha256": hashlib.sha256(
                        a.regular_receivers.read_bytes()
                    ).hexdigest(),
                }
                if conditional is not None
                else {}
            ),
        }
    if a.reference_roster:
        source = json.loads(a.reference_roster.read_text())
        selected = source["selected"]
        if (
            len(selected) != 12
            or len(set(selected)) != 12
            or not set(selected) <= set(ids)
            or source["population"] != 324
        ):
            raise ValueError("Expected the original twelve reference-editable designs")
        manifest = {
            "population": len(ids),
            "selection_rule": "prior_reference_editable_cohort",
        }
    if not selected:
        raise ValueError("No newly propagated gather edits")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "selection.json",
        {**manifest, "selected": selected},
    )
    base, pairs, bands = (
        load_models(a.prior)["conditional"],
        read_pairs(a.partner_prior),
        training_bands(a.bands, "keyed"),
    )
    for gid in selected:
        stable = gid.split(":")[0]
        batch, body, sid = stable.split("__")
        name = sid + "_specification.json"
        native = json.loads((a.dataset / batch / body / sid / name).read_text())
        _, indexed = load_indexed_native(native)
        target = chains[gid]
        key = pair(target["short"], target["long"])
        matches = [idx for idx, s in indexed.items() if pair(s.a, s.b) == key]
        if (
            len(matches) != 1
            or records[gid]["messages"][-1] != clean[gid]["messages"][-1]
        ):
            raise ValueError("Invalid native target or program")
        truth = clean[gid]["messages"][-1]["content"][0]["text"]
        geom = records[gid]["geometry_text"]
        obj = json.loads(geom)
        ref, ref_graph, c_issues = text_to_pattern(
            truth, geometry_text=clean[gid]["geometry_text"]
        )
        raw, oracle, issues = text_to_pattern(truth, geometry_text=geom)
        if schema_violations(c_issues + issues):
            raise ValueError("Invalid reference pattern")
        pred = preds[gid]["text"]
        partner, _ = lookup(obj, base, pairs, "attributed")
        ref_trial, intended = edit(ref, ref_graph, ref_graph, target, ref)
        if not ref_trial["propagated"]:
            raise ValueError("Clean edit no longer succeeds")
        arms = {"reference": (ref, ref_trial, intended)}
        for method, rule, policy, model in (
            ("raw_edit", "model", None, None),
            ("original", "model", "original", base),
            ("attributed", "model", "partner", partner),
            ("length", "length", "partner", partner),
        ):
            g = full_prediction(pred, obj["stitches"], rule)
            p, graph, issues = text_to_pattern(json.dumps(g), geometry_text=geom)
            if schema_violations(issues):
                raise ValueError("Undecodable comparator graph")
            start = p
            if policy:
                start, decision = repair(geom, pred, rule, model, bands)
                metrics = score(start, ref, samples(raw), oracle)
                previous = repairs[rule][gid]["sparse"]["policies"][policy]
                if (
                    decision["choice"] != previous["choice"]
                    or abs(metrics["mae_mm"] - previous["mae_mm"]) > 1e-6
                    or metrics["checks_pass"] != previous["checks_pass"]
                ):
                    raise ValueError(
                        "Archived repair disagrees with exported candidate"
                    )
            trial, edited = edit(start, graph, oracle, target, p)
            saved = (
                rows[gid].get("raw_edit")
                if method == "raw_edit"
                else rows[gid]["edits"].get(policy)
                if rule == "model"
                else None
            )
            if saved is not None:
                if trial["propagated"] != saved["propagated"]:
                    raise ValueError("Archived edit disagrees with exported outcome")
                if trial["propagated"]:
                    mae = np.linalg.norm(
                        samples(edited[5]) - samples(intended[5]), axis=1
                    ).mean()
                    if abs(mae - saved["edited_mae_mm"]) > 1e-6:
                        raise ValueError("Different final edited outline")
            arms[method] = start, trial, edited
        for method, (start, trial, patterns) in arms.items():
            for delta in (0, 5):
                spec, error = native_edges(native, patterns.get(delta, start))
                folder = a.out / sid / f"{method}_{delta}"
                folder.mkdir(parents=True, exist_ok=True)
                record_json(folder / name, spec)
                record_json(
                    folder / "export.json",
                    {
                        "id": stable,
                        "method": method,
                        "delta_mm": delta,
                        "stitch": matches[0],
                        "roundtrip_max_mm": error,
                        "edit_accepted": trial.get(str(delta), {}).get(
                            "accepted", False
                        ),
                        "propagated": trial["propagated"],
                        "short": target["short"],
                        "long": target["long"],
                        "factor": target["ratio"],
                        "input_short_mm": target["input_short_mm"],
                    },
                )
    path = a.out / "ids.txt"
    roster = "".join(g.split(":")[0] + "\n" for g in selected)
    if path.exists() and path.read_text() != roster:
        raise ValueError("Output roster differs")
    if not path.exists():
        with path.open("x") as f:
            f.write(roster)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "sparse",
        "clean",
        "predictions",
        "routed-edits",
        "chain",
        "model-repairs",
        "length-repairs",
        "prior",
        "partner-prior",
        "bands",
        "dataset",
        "out",
    ):
        parser.add_argument("--" + k, type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--reference-roster",
        type=Path,
        help="Use the earlier cohort selected on clean edit feasibility",
    )
    selection.add_argument(
        "--replication-exclude",
        action="append",
        type=Path,
        help="Hash-rank a new clean-editable cohort after excluding these prior rosters",
    )
    parser.add_argument("--regular-receivers", type=Path)
    args = parser.parse_args()
    if args.regular_receivers and not args.replication_exclude:
        parser.error("--regular-receivers requires the previous rosters")
    run(args)
