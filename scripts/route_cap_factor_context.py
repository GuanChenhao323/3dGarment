"""Route sleeve-amount correction using independently predicted equal seams off the cap."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from calibrate_seam_residuals import relations
from calibrate_sleeve_repair_harm import statistics
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from fit_bilateral_sleeve_factors import factor_densities
from infer_shared_construction_factors import oriented_lengths
from learn_cap_factor_context import load_heads, predict_factors
from learn_paired_panel_repairs import load
from learn_panel_seam_context import predict
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from repair_localized_sleeves import ARMS, evaluate_case
from transfer_sleeve_witnesses import cap_edges, held_out_models


def gate_scores(geo, fit, net):
    cap = list(cap_edges(geo).values())
    keys = {pair(*e) for e in cap}
    sizes = oriented_lengths(geo)
    obs = np.array([sizes[e][0] / sizes[e][1] for e in cap])
    evidence = [
        factor_densities(obs, 0, {**fit, "noise": [regime]})[-1].sum()
        for regime in fit["noise"]
    ]
    pred = relations(json.dumps({"constraints": predict(net, geo)}))
    candidates = [
        abs(x - y)
        for a, b, _, x, y in geo["stitches"]
        if pair(a, b) not in keys
        and len(pred.get(pair(a, b), [])) == 1
        and pred[pair(a, b)][0][0] == "seam_equal"
    ]
    off = (
        sum(x > 3 for x in candidates) / len(candidates)
        if len(candidates) >= 4
        else 0.0
    )
    return {
        "cap": float(evidence[-1] / sum(evidence)),
        "other_seams": off,
        "n_other": len(candidates),
    }


def choose_cutoffs(rows):
    out = {}
    for name in ("cap", "other_seams"):
        worst = {}
        for r in rows:
            if r["view"] in ("clean", "sparse"):
                worst[r["id"]] = max(worst.get(r["id"], 0.0), r["gate"][name])
        vals = sorted(worst.values())
        out[name] = vals[-1 - len(vals) // 20]
    return out


def calibrate(a):
    det = json.loads((a.detection / "results.json").read_text())
    fit = json.loads(a.fit.read_text())
    if json.loads((a.detection / "registration.json").read_text())["fit"] != digest(
        a.fit
    ):
        raise ValueError("Different detector training fit")
    torch.set_num_threads(1)
    groups = {}
    for cohort in ("calibration", "test"):
        selected = [r for r in det["rows"] if r["cohort"] == cohort]
        ids = {r["id"] for r in selected}
        designs = {r["design"] for r in selected}
        if designs & set(fit["designs"]):
            raise ValueError("Training overlap")
        net = held_out_models(a.archive, a.training_clean, designs)["paired"]
        rows = []
        for view, src in (("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad)):
            data = selected_rows(src, None, ids)
            for rid, r in data.items():
                rows.append(
                    {
                        "id": rid,
                        "view": view,
                        "gate": gate_scores(json.loads(r["geometry_text"]), fit, net),
                    }
                )
        groups[cohort] = rows
        if cohort == "calibration":
            cut = choose_cutoffs(rows)
            a.out.mkdir(parents=True, exist_ok=True)
            record_json(
                a.out / "calibration.json",
                {
                    "source": digest(Path(__file__)),
                    "fit": digest(a.fit),
                    "detector": digest(a.detection / "results.json"),
                    "model": digest(a.model),
                    "predictor": digest(a.archive / "paired.pt"),
                    "cutoffs": cut,
                    "n": len(ids),
                    "criterion": "at most 5% of clean/sparse calibration garment pairs activate",
                },
            )
    record_json(
        a.out / "gates.json",
        {
            "calibration": digest(a.out / "calibration.json"),
            "rows": groups["test"],
            "active": {
                v: {
                    k: sum(
                        r["gate"][k] > cut[k] for r in groups["test"] if r["view"] == v
                    )
                    for k in cut
                }
                for v in ("clean", "sparse", "broad")
            },
        },
    )


def replay(a):
    torch.set_num_threads(1)
    cal = json.loads((a.gates / "calibration.json").read_text())
    gates = json.loads((a.gates / "gates.json").read_text())
    if (
        cal["source"] != digest(Path(__file__))
        or cal["model"] != digest(a.model)
        or cal["detector"] != digest(a.detection / "results.json")
        or cal["fit"] != digest(a.fit)
        or cal["predictor"] != digest(a.archive / "paired.pt")
        or gates["calibration"] != digest(a.gates / "calibration.json")
    ):
        raise ValueError("Mismatched frozen regime gate")
    risk = json.loads((a.risk / "calibration.json").read_text())
    rp = json.loads((a.risk / "protocol.json").read_text())
    ca = risk["selected"]["0.1"]["mixture"]
    cuts = {ca: rp["grid"][ca]}
    if rp["weights"] != digest(a.weights):
        raise ValueError("Different repair weights")
    trace = {(r["id"], r["view"]): r["gate"] for r in gates["rows"]}
    det = json.loads((a.detection / "results.json").read_text())
    sub = [r for r in det["rows"] if r["cohort"] == "test"]
    ids = set(sorted({r["id"] for r in sub})[: a.limit])
    fit = json.loads(a.fit.read_text())
    doc = json.loads(a.model.read_text())
    if doc["fit"] != digest(a.fit):
        raise ValueError("Unmatched trained heads")
    heads = load_heads(doc)
    weights, _ = load(a.weights)
    net = held_out_models(a.archive, a.training_clean, {r["design"] for r in sub})[
        "paired"
    ]
    clean = selected_rows(a.clean, None, ids)
    cases = {}
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "gates": digest(a.gates / "gates.json"),
            "risk": digest(a.risk / "calibration.json"),
            "model": digest(a.model),
            "limit": a.limit,
            "primary": "pooled automatic mask, outline correction when non-cap predicted equal seams show broad damage",
            "solver": digest(Path(__file__).with_name("repair_localized_sleeves.py")),
        },
    )
    names = set()
    for view, src in (("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad)):
        raw = clean if view == "clean" else selected_rows(src, None, ids)
        for row in sub:
            rid = row["id"]
            if rid not in ids or row["view"] != view:
                continue
            short = rid.split("__")[-1].split(":")[0] + "_" + view + ".json"
            file = a.out / short
            if not file.exists():
                factors, _ = predict_factors(
                    json.loads(raw[rid]["geometry_text"]), fit, heads
                )
                g = trace[rid, view]
                variants = {
                    "lengths": factors["lengths"],
                    "outline": factors["outline"],
                    "cap_gate": factors[
                        "outline" if g["cap"] > cal["cutoffs"]["cap"] else "mixture"
                    ],
                    "other_seams_gate": factors[
                        (
                            "outline"
                            if g["other_seams"] > cal["cutoffs"]["other_seams"]
                            else "mixture"
                        )
                    ],
                    "known_noise": factors["outline" if view == "broad" else "mixture"],
                }
                overrides = {
                    mask + "/" + k: (mask, [v[0], v[0], v[1], v[1]])
                    for mask in ("mixture", ca)
                    for k, v in variants.items()
                }
                rec = evaluate_case(
                    raw[rid],
                    clean[rid],
                    row,
                    det["thresholds"],
                    net,
                    weights,
                    fit,
                    extra_cuts=cuts,
                    factor_overrides=overrides,
                )
                orig = json.loads((a.risk / ("test_" + short)).read_text())
                for k in (*ARMS, ca):
                    if rec["arms"][k] != orig["arms"][k]:
                        raise ValueError("Change in canonical decoder/solver replay")
                rec["gate"] = g
                rec["side_factors"] = variants
                record_json(file, rec)
            rec = json.loads(file.read_text())
            names.update(rec["arms"])
            cases.setdefault(rid, {})[view] = rec
    record_json(
        a.out / "summary.json", {k: statistics(cases, k) for k in sorted(names)}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="cmd", required=True)
    for name, extras in (("calibrate", ()), ("replay", ("risk", "gates", "weights"))):
        q = s.add_parser(name)
        for k in (
            "model",
            "fit",
            "archive",
            "training-clean",
            "detection",
            "clean",
            "sparse",
            "broad",
            "out",
            *extras,
        ):
            q.add_argument("--" + k, type=Path, required=True)
        if name == "replay":
            q.add_argument("--limit", type=int)
    a = p.parse_args()
    (calibrate if a.cmd == "calibrate" else replay)(a)
