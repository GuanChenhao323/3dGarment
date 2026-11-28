"""Measure which unrequested dimensions follow a change of intended native draft."""

import argparse
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json

from sewable.core.pattern import load_garmentcode


def response_scores(native, predicted, single):
    """Rows correspond to the two possible edits, columns to the same material edges."""
    expected = native[1] - native[0]
    observed = predicted[1] - predicted[0]
    power = np.dot(expected, expected)
    correct = np.mean(abs(predicted - native), axis=1)
    swapped = np.mean(abs(predicted - native[::-1]), axis=1)
    return {
        "edges": native.shape[1],
        "native_change_rms_mm": float(np.sqrt(np.mean(expected**2))),
        "predicted_change_rms_mm": float(np.sqrt(np.mean(observed**2))),
        "response_error_rms_mm": float(np.sqrt(np.mean((observed - expected) ** 2))),
        "response_projection": float(observed @ expected / power)
        if power > 1e-10
        else None,
        "correct_mae_mm": correct.tolist(),
        "swapped_mae_mm": swapped.tolist(),
        "single_inferred_graph_mae_mm": np.mean(abs(single - native), axis=1).tolist(),
        "swapped_minus_correct_mean_mae_mm": float(np.mean(swapped - correct)),
    }


def score(row, case, source):
    def read(p):
        return json.loads(p.read_text())

    gid = row["id"]
    sid = gid.split("__")[-1]
    edits = read(case / "edits.json")
    names = row["pair"]["controls"]
    if edits["id"] != gid or source["id"] != gid:
        raise ValueError("Different native intervention or solver input")
    short, long = (tuple(source["request"][key]) for key in ("short", "long"))
    query = tuple(edits["selected_edge"])
    if query in (short, long):
        raise ValueError("Duplicate edit measurement")
    vectors = {}
    topology = None
    source_hash = None
    for arm in (
        "A",
        "B",
        "single",
        "attributed_A",
        "attributed_B",
        "length_A",
        "length_B",
    ):
        export = read(case / arm / "export.json")
        if (
            export["arm"] != arm
            or export["id"] != gid
            or export["controls"] != names
            or export["roundtrip_max_mm"] > 1e-5
        ):
            raise ValueError("Export provenance or geometry differs")
        p = load_garmentcode(case / arm / (sid + "_specification.json"))
        ids = [(n, i) for n in sorted(p.panels) for i in range(len(p.panels[n].edges))]
        signature = [
            (key, tuple(p.panels[key[0]].endpoints[key[1]]), p.edge(key).kind)
            for key in ids
        ]
        if topology is None:
            topology, source_hash = signature, export["source_sha256"]
        if signature != topology or source_hash != export["source_sha256"]:
            raise ValueError("Edge correspondence or source pattern differs")
        vectors[arm] = np.array([p.edge(k).length() for k in ids])
    out = {
        "id": gid,
        "query": list(query),
        "requests_mm": [edits["rounded_requests_mm"][n][1] for n in names],
        "controls": names,
        "methods": {},
    }
    native = np.stack([vectors["A"], vectors["B"]])
    if (
        np.max(abs(np.floor(native[:, ids.index(query)] + 0.5) - out["requests_mm"]))
        > 0
    ):
        raise ValueError("Native and supplied measurements differ")
    masks = {
        "queried_edge": [k == query for k in ids],
        "other_edges": [k not in (short, long, query) for k in ids],
        "other_panels": [k[0] not in (short[0], long[0], query[0]) for k in ids],
    }
    for method in ("attributed", "length"):
        yp = np.stack([vectors[method + "_A"], vectors[method + "_B"]])
        out["methods"][method] = {
            "both_passed": all(
                edits["results"][n][method]["two"]["passed"] for n in names
            ),
            "regions": {
                region: response_scores(
                    native[:, mask], yp[:, mask], vectors["single"][mask]
                )
                for region, mask in masks.items()
                if any(mask)
            },
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "fixed", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--available-only", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for row in json.loads((a.study / "selection.json").read_text()):
        sid = row["id"].split("__")[-1]
        case = a.study / sid
        if a.available_only and not (case / "length_B" / "export.json").is_file():
            continue
        source = json.loads((a.fixed / row["cohort"] / (sid + ".json")).read_text())
        record_json(a.out / (sid + ".json"), score(row, case, source))
        print(sid, flush=True)


if __name__ == "__main__":
    main()
