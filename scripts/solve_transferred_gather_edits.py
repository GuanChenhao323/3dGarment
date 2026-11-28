"""Apply conditional training responses as soft pattern dimensions in the existing solver."""

import argparse
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import training_bands
from export_repair_spec import native_edges
from measure_secondary_gather_edit import evaluate
from paired_panel_prior import read_pairs
from panel_shape_prior import load_models
from prepare_recovered_drapes import record_json
from score_alternative_edit_motion import response_scores
from trace_sparse_repairs import by_id
from transfer_edit_response_field import predict

from sewable.core.pattern import load_garmentcode


def run(a):
    data = [by_id(p, 500) for p in (a.sparse, a.clean, a.predictions)]
    baseline = by_id(a.baseline_predictions, 500) if a.baseline_predictions else None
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
        revised = False
        if baseline is not None:
            from pool_gather_factors import refine

            expected, changes = refine(inp[0], baseline[key]["text"], "localized")
            if json.loads(expected) != json.loads(inp[2]):
                raise ValueError(
                    "Predictions differ beyond the localized gather-factor intervention"
                )
            revised = bool(changes)
            if revised:
                record_json(out / "factor_changes.json", changes)
        short, long = [tuple(x["request"][k]) for k in ("short", "long")]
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
        )
        if q["selected_edge"] and tuple(q["selected_edge"]) != query:
            raise ValueError("Training query differs")
        slopes = {k: float(np.mean(v)) for k, v in fields.items()}
        record_json(
            out / "donors.json",
            {
                "id": gid,
                "donors": donors,
                "slopes": [[list(k), s] for k, s in sorted(slopes.items())],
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
        for correlated in (False, True):
            for adapt in (False, True):
                policy = ("transfer" if correlated else "static") + (
                    "_ease" if adapt else "_fixed"
                )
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
                    response_slopes=slopes
                    if correlated
                    else dict.fromkeys(slopes, 0.0),
                    adapt_ease=adapt,
                    revised_model_factors=revised,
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
    run(p.parse_args())
