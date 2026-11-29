"""Test whether unedited sleeve segments support replacing a predicted gather factor."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from measure_secondary_gather_edit import decode
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import oriented_lengths, view_identity
from learn_paired_panel_repairs import implicated_edges, load, proposed
from prepare_recovered_drapes import record_json
from propagate_mirrored_gather import propagate_sleeve_cap
from repair_with_contextual_amounts import (
    bilateral,
    counterparts,
    repair_from_peer_amount,
)
from summarize_confirmed_edits import edit_outcome


def witness_votes(group, target, donor, lengths, factors, replacement, omit_donor):
    counts = [0, 0]
    evidence = []
    for change in group:
        edge = tuple(map(tuple, change["edge"]))
        if edge == target or (omit_donor and edge == donor):
            continue
        a, b = lengths[edge]
        residuals = [a / r - b for r in (factors[edge], replacement)]
        for i, error in enumerate(residuals):
            counts[i] += abs(error) <= 3
        evidence.append(
            {
                "edge": change["edge"],
                "old": factors[edge],
                "lengths": [a, b],
                "residual_mm": residuals,
            }
        )
    return counts, evidence


def run(a):
    prior = json.loads((a.edits / "protocol.json").read_text())
    geom_protocol = json.loads(a.repair_roster.read_text())
    full = set(json.loads(a.full.read_text())["ids"])
    data, pred = [selected_rows(f, None, full) for f in (a.damaged, a.predictions)]
    prediction_hash = hashlib.sha256(
        json.dumps([(k, v["text"]) for k, v in sorted(pred.items())]).encode()
    ).hexdigest()
    if (
        prediction_hash != prior["predictions"]
        or view_identity(data) != geom_protocol["damage"]
        or prior["weights"] != hashlib.sha256(a.weights.read_bytes()).hexdigest()
        or not set(prior["ids"]) <= set(geom_protocol["ids"])
    ):
        raise ValueError("Edit traces and analysis inputs differ")
    models, _ = load(a.weights)
    results = []
    for rid in prior["ids"]:
        f = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
        row = json.loads((a.edits / f).read_text())
        if row["id"] != rid:
            raise ValueError("Different edit target")
        if not row["eligible_gathers"]:
            continue
        scores = {k: edit_outcome(v) == "passed" for k, v in row["arms"].items()}
        base, coupled = (
            scores.get(k, False) for k in ("original", "mirrored_sleeve_cap")
        )
        values = {
            "original": base,
            "supported_group": base,
            "include_donor_vote": base,
            "external_votes": base,
        }
        trace = {"id": rid, "outcomes": values}
        if row.get("group_updates", 0) > 1:
            cad = data[rid]["geometry_text"]
            geo, text = json.loads(cad), pred[rid]["text"]
            labels = relations(text)
            target = labels[tuple(map(tuple, row["pair"]))][0]
            edge = tuple(map(tuple, target[1:3]))
            raw, graph = decode(text, cad)
            old, _ = proposed(
                raw, geo, {}, models, "geometry", implicated_edges(geo, labels)
            )
            fixed = repair_from_peer_amount(
                raw, geo, labels, models, old, "quieter_peer"
            )
            ratio = bilateral(geo, labels, models)["quieter_peer"][edge]
            _, group = propagate_sleeve_cap(fixed, graph, graph, edge, ratio, True)
            if not group or len(group) != row["group_updates"]:
                raise ValueError("Inconsistent predicted propagation group")
            lengths = oriented_lengths(geo)
            donor = counterparts(lengths)[edge]
            factors = {tuple(map(tuple, x["edge"])): x["old"] for x in group}
            trace.update(
                target=list(map(list, edge)),
                donor=list(map(list, donor)),
                replacement=ratio,
                predicted=target[3],
                votes={},
            )
            values["supported_group"] = coupled
            for arm, omit in (("include_donor_vote", False), ("external_votes", True)):
                counts, evidence = witness_votes(
                    group, edge, donor, lengths, factors, ratio, omit
                )
                transfer = counts[1] > counts[0]
                trace["votes"][arm] = {
                    "counts": counts,
                    "witnesses": evidence,
                    "transferred": transfer,
                }
                values[arm] = coupled if transfer else base
        results.append(trace)
    if not results:
        raise ValueError("No eligible edits")
    summary = {}
    draws = np.random.default_rng(0).integers(len(results), size=(5000, len(results)))
    for arm in results[0]["outcomes"]:
        diff = np.array(
            [int(r["outcomes"][arm]) - int(r["outcomes"]["original"]) for r in results]
        )
        summary[arm] = {
            "both": sum(r["outcomes"][arm] for r in results),
            "gained": int((diff > 0).sum()),
            "lost": int((diff < 0).sum()),
            "changed_graph": sum(
                (
                    r.get("votes", {}).get(arm, {}).get("transferred", False)
                    if arm != "supported_group"
                    else "votes" in r
                )
                for r in results
            ),
            "paired_ci95_pp": (
                100 * np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
            ).tolist(),
        }
    record_json(
        a.out,
        {
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "edit_protocol": hashlib.sha256(
                (a.edits / "protocol.json").read_bytes()
            ).hexdigest(),
            "eligible": len(results),
            "summary": summary,
            "rows": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "full",
        "edits",
        "repair-roster",
        "predictions",
        "damaged",
        "weights",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
