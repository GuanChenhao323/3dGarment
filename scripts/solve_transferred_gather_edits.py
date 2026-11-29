"""Apply conditional training responses as soft pattern dimensions in the existing solver."""

import argparse
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import training_bands
from export_repair_spec import native_edges
from measure_secondary_gather_edit import evaluate
from paired_panel_prior import read_pairs
from panel_shape_prior import load_models, topology
from prepare_recovered_drapes import record_json
from score_alternative_edit_motion import response_scores
from trace_sparse_repairs import by_id
from transfer_edit_response_field import predict

from sewable.core.pattern import load_garmentcode


def replace_requested_seam(prediction, reference, short, long):
    """Isolate a single declared seam for a labeled diagnostic intervention."""
    target = {short, long}

    def matching(graph):
        return [
            i
            for i, c in enumerate(graph["constraints"])
            if c[0] in ("gather", "ease", "seam_equal")
            and {tuple(c[1]), tuple(c[2])} == target
        ]

    obj, truth = json.loads(prediction), json.loads(reference)
    (i,), (j,) = matching(obj), matching(truth)
    before, after = obj["constraints"][i], truth["constraints"][j]
    obj["constraints"][i] = after
    return json.dumps(obj), {"before": before, "after": after}


def run(a):
    data = [by_id(p, 500) for p in (a.sparse, a.clean, a.predictions)]
    baseline = by_id(a.baseline_predictions, 500) if a.baseline_predictions else None
    proposals = {}
    if a.edit_length_evidence:
        evidence = json.loads(a.edit_length_evidence.read_text())
        if evidence["policy"] not in (
            "masked-length-ease-to-gather-v1",
            "both-edge-agreement-v1",
        ):
            raise ValueError("Unexpected seam intervention")
        for change in evidence["changes"]:
            edges = frozenset(map(tuple, change["edges"]))
            key = (change["id"], edges)
            if key in proposals or not all(
                frozenset(map(tuple, change[name][1:3])) == edges
                and change[name][0] == kind
                for name, kind in (("before", "ease"), ("after", "gather"))
            ):
                raise ValueError("Ambiguous requested seam intervention")
            proposals[key] = change
    regular = (
        set(json.loads(a.regular_panels.read_text())["supported"])
        if a.regular_panels
        else set()
    )
    held = {r["id"].split(":")[0] for r in data[0].values()}
    index = json.loads((a.queries / "donors.json").read_text())["neighbors"]
    base = load_models(a.prior)["conditional"]
    pairs = read_pairs(a.partner_prior)
    bands = training_bands(a.bands, "keyed")
    for row in json.loads((a.study / "selection.json").read_text()):
        gid = row["id"]
        batch, body, sid = gid.split("__")
        case = a.study / sid
        if a.available_only and not (case / "length_B" / "export.json").exists():
            continue
        out = a.out / sid
        out.mkdir(parents=True, exist_ok=True)
        q = json.loads((a.queries / (sid + ".json")).read_text())
        x = json.loads((a.fixed / row["cohort"] / (sid + ".json")).read_text())
        prior = json.loads((case / "edits.json").read_text())
        if x["id"] != gid or prior["id"] != gid:
            raise ValueError("Mismatched target")
        key = gid + ":geo2con"
        inp = [data[0][key], data[1][key], data[2][key]["text"]]
        regular_names = {
            p["name"]
            for p in json.loads(inp[0]["geometry_text"])["panels"]
            if topology(p) in regular
        }
        revised = False
        if baseline is not None:
            from pool_gather_factors import refine

            expected, changes = refine(inp[0], baseline[key]["text"], a.factor_policy)
            if json.loads(expected) != json.loads(inp[2]):
                raise ValueError(
                    "Predictions differ beyond the specified gather-factor intervention"
                )
            revised = bool(changes)
            if revised:
                record_json(out / "factor_changes.json", changes)
        short, long = [tuple(x["request"][k]) for k in ("short", "long")]
        repair_prediction = None
        change = proposals.get((key, frozenset((long, short))))
        if change:
            repair_prediction = inp[2]
            graph = json.loads(inp[2])
            (slot,) = [
                i for i, c in enumerate(graph["constraints"]) if c == change["before"]
            ]
            graph["constraints"][slot] = change["after"]
            inp[2] = json.dumps(graph)
            revised = True
            record_json(out / "edit_length_evidence.json", change)
        if a.oracle_requested_seam:
            corrected, intervention = replace_requested_seam(
                inp[2], inp[1]["messages"][-1]["content"][0]["text"], short, long
            )
            repair_prediction = (
                inp[2] if a.oracle_requested_seam == "edit" else corrected
            )
            if a.oracle_requested_seam != "repair":
                inp[2] = corrected
            revised = revised or intervention["before"] != intervention["after"]
            intervention["stage"] = a.oracle_requested_seam
            record_json(out / "oracle_requested_seam.json", intervention)
        query = tuple(prior["selected_edge"])
        fields, donors = predict(
            a.dataset,
            gid,
            json.loads(inp[0]["geometry_text"]),
            q,
            index,
            short,
            long,
            held,
            primary_response=a.primary_response,
        )
        if q["selected_edge"] and tuple(q["selected_edge"]) != query:
            raise ValueError("Training query differs")
        estimates = {k: np.mean(v, axis=0) for k, v in fields.items()}
        slopes = {
            k: float(v[1] if a.primary_response else v) for k, v in estimates.items()
        }
        primary = (
            {k: float(v[0]) for k, v in estimates.items()}
            if a.primary_response
            else None
        )
        record_json(
            out / "donors.json",
            {
                "id": gid,
                "donors": donors,
                "slopes": [[list(k), s] for k, s in sorted(slopes.items())],
                **(
                    {
                        "primary_slopes": [
                            [list(k), s] for k, s in sorted(primary.items())
                        ]
                    }
                    if primary is not None
                    else {}
                ),
            },
        )
        names = row["pair"]["controls"]
        src = json.loads(
            (a.dataset / batch / body / sid / (sid + "_specification.json")).read_text()
        )
        ns = [
            load_garmentcode(case / arm / (sid + "_specification.json"))
            for arm in ("A", "B")
        ]
        edges = [
            (n, i)
            for n, p in sorted(ns[0].panels.items())
            for i in range(len(p.edges))
            if (n, i) not in (short, long, query)
        ]

        def vector(p, indices=tuple(edges)):
            return [p.edge(k).length() for k in indices]

        truth = np.array([vector(p) for p in ns])
        zero = dict.fromkeys(slopes, 0.0)
        variants = {"static": (zero, None), "transfer": (slopes, None)}
        if a.primary_response:
            variants = {
                "anchored_secondary": (slopes, zero),
                "joint_response": (slopes, primary),
            }
        if a.regular_panels:
            variants["regular_only"] = ({}, {})
        for name, (secondary_field, primary_field) in variants.items():
            for adapt in (True,) if a.regular_panels else (False, True):
                policy = name + ("_ease" if adapt else "_fixed")
                folder = out / policy
                folder.mkdir(exist_ok=True)
                if (folder / "results.json").is_file():
                    continue
                patterns = {}
                result = evaluate(
                    x,
                    inp,
                    base,
                    pairs,
                    bands,
                    a.dataset,
                    "transferred",
                    q["selected_edge"],
                    deployed=patterns,
                    response_slopes=secondary_field,
                    adapt_ease=adapt,
                    revised_model_factors=revised,
                    repair_prediction=repair_prediction,
                    regular_panels=regular_names,
                    primary_slopes=primary_field,
                )
                measures = {}
                for method in ("attributed", "length"):
                    answers = [patterns[method, n, True] for n in names]
                    original = patterns[method, names[0], False]
                    scored = response_scores(
                        truth,
                        np.array([vector(p) for p in answers]),
                        np.array(vector(original)),
                    )
                    scored["one_dimension_same_graph_mae_mm"] = scored.pop(
                        "single_inferred_graph_mae_mm"
                    )
                    measures[method] = scored
                    for arm, p in zip(("A", "B"), answers, strict=True):
                        dest = folder / (method + "_" + arm)
                        dest.mkdir(exist_ok=True)
                        spec, err = native_edges(src, p)
                        if err > 1e-5:
                            raise ValueError("Solver outline did not round-trip")
                        record_json(dest / (sid + "_specification.json"), spec)
                record_json(
                    folder / "results.json",
                    {
                        "id": gid,
                        "query": query,
                        "regions": measures,
                        "trials": result["results"],
                        "policy": policy,
                        **(
                            {"regular_panels": sorted(regular_names)}
                            if a.regular_panels
                            else {}
                        ),
                        "controls": names,
                    },
                )
                print(
                    sid,
                    policy,
                    measures["attributed"]["response_error_rms_mm"],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "study",
        "fixed",
        "queries",
        "dataset",
        "sparse",
        "clean",
        "predictions",
        "prior",
        "partner-prior",
        "bands",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--available-only", action="store_true")
    p.add_argument("--baseline-predictions", type=Path)
    p.add_argument("--primary-response", action="store_true")
    p.add_argument("--regular-panels", type=Path)
    intervention = p.add_mutually_exclusive_group()
    intervention.add_argument(
        "--edit-length-evidence",
        type=Path,
        help="Apply a training-derived requested seam proposal during editing only.",
    )
    intervention.add_argument(
        "--oracle-requested-seam",
        nargs="?",
        choices=("repair", "edit", "both"),
        const="both",
        help="Diagnostic only. Substitute the program declaration at the requested seam.",
    )
    p.add_argument(
        "--factor-policy", choices=("localized", "leave_one_out"), default="localized"
    )
    args = p.parse_args()
    if args.regular_panels and not args.primary_response:
        p.error("--regular-panels requires --primary-response")
    run(args)
