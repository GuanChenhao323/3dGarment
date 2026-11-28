"""Transfer signed changes of unrequested edge lengths from disjoint training programs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json
from replay_fixed_fullness_edits import DRAFT_ERRORS
from trace_sparse_repairs import by_id
from transfer_gather_query import key_panels, matching_panels, response_bank

from sewable.core.pattern import load_garmentcode


def read_lengths(path):
    p = load_garmentcode(path)
    return {
        (n, i): e.length() for n, pn in p.panels.items() for i, e in enumerate(pn.edges)
    }


def predict(
    dataset, gid, inputs, bank, manifest, short, long, held, *, primary_response=False
):
    if bank["id"] != gid or [d["id"] for d in bank["donors"]] != [
        entry[1] for entry in manifest.get(gid, [])
    ]:
        raise ValueError("Mismatched training donor index")
    slopes = defaultdict(list)
    donors = []
    if not bank["selected_edge"]:
        return slopes, donors
    query = tuple(bank["selected_edge"])
    panels = key_panels(inputs)
    for d in bank["donors"]:
        donor = d["id"]
        if donor in held:
            raise ValueError("Validation identity in training donors")
        batch, body, sid = donor.split("__")
        p = load_garmentcode(
            dataset / batch / body / sid / (sid + "_specification.json")
        )
        matches = matching_panels(p, panels, bank.get("vertex_order", "native"))
        if query[0] not in matches:
            continue
        try:
            field, diag = response_bank(
                dataset,
                donor,
                short,
                long,
                query=query,
                all_feasible=bank.get("all_feasible", False),
                primary_response=primary_response,
            )
        except DRAFT_ERRORS as err:
            donors.append({"id": donor, "error": str(err)})
            continue
        for k, value in field.items():
            if k[0] in matches:
                slopes[k].append(value)
        donors.append({"id": donor, "estimates": len(field), **diag})
    return slopes, donors


def run(a):
    records = by_id(a.sparse, 500)
    held = {r["id"].split(":")[0] for r in records.values()}
    manifest = json.loads((a.queries / "donors.json").read_text())["neighbors"]
    a.out.mkdir(parents=True, exist_ok=True)
    for row in json.loads((a.study / "selection.json").read_text()):
        gid = row["id"]
        sid = gid.split("__")[-1]
        case = a.study / sid
        if a.available_only and not (case / "length_B" / "export.json").exists():
            continue
        out = a.out / (sid + ".json")
        if out.exists():
            continue
        trial = json.loads((case / "edits.json").read_text())
        rec = records[gid + ":geo2con"]
        x = json.loads((a.fixed / row["cohort"] / (sid + ".json")).read_text())
        if x["id"] != gid or trial["id"] != gid:
            raise ValueError("Unexpected source roster")
        short, long = [tuple(x["request"][k]) for k in ("short", "long")]
        q = json.loads((a.queries / (sid + ".json")).read_text())
        slopes, donors = predict(
            a.dataset,
            gid,
            json.loads(rec["geometry_text"]),
            q,
            manifest,
            short,
            long,
            held,
        )
        query = tuple(trial["selected_edge"])
        if q["selected_edge"] and tuple(q["selected_edge"]) != query:
            raise ValueError("Solver used different measurement")
        u, v = row["pair"]["controls"]
        request = (
            trial["rounded_requests_mm"][v][1] - trial["rounded_requests_mm"][u][1]
        )
        # Only these two requested values may enter the predictor. Read targets after prediction.
        values = {k: request * float(np.mean(y)) for k, y in slopes.items()}

        native_a, native_b, pred_a, pred_b = [
            read_lengths(case / arm / (sid + "_specification.json"))
            for arm in ("A", "B", "attributed_A", "attributed_B")
        ]
        rows = []
        for k in sorted(native_a.keys() - {short, long, query}):
            rows.append(
                {
                    "edge": k,
                    "native_mm": native_b[k] - native_a[k],
                    "transfer_mm": values.get(k, 0.0),
                    "solver_mm": pred_b[k] - pred_a[k],
                    "donors": len(slopes.get(k, [])),
                }
            )
        scores = {
            m: float(np.sqrt(np.mean([(r[m] - r["native_mm"]) ** 2 for r in rows])))
            for m in ("transfer_mm", "solver_mm")
        }
        scores["zero_mm"] = float(np.sqrt(np.mean([r["native_mm"] ** 2 for r in rows])))
        record_json(
            out,
            {
                "id": gid,
                "query": query,
                "request_difference_mm": request,
                "donors": donors,
                "edges": rows,
                "rms_unrequested_mm": scores,
            },
        )
        print(sid, scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "fixed", "queries", "sparse", "dataset", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--available-only", action="store_true")
    run(p.parse_args())
