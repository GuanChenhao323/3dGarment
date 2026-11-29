"""Separate localization, factor error, and endpoint-step error on decoded sleeve joins."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from fit_bilateral_sleeve_factors import posterior_factors
from infer_shared_construction_factors import oriented_lengths
from learn_paired_panel_repairs import load
from learn_panel_seam_context import predict
from localize_sleeve_damage import digest
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from repair_localized_sleeves import evaluate_case, selections
from repair_single_endpoint import choices, guarded_proposal
from score_repair_geometry import samples
from sewable.core.constraints import GATHER_MIN
from transfer_sleeve_witnesses import cap_edges, held_out_models


def trim_move(raw, op, side, tol_mm):
    name, vertex, tip, delta, magnitude, alignment = side
    long, short = tuple(op[1]), tuple(op[2])
    ref = long if long[0] == name else short
    if ref[0] != name or long[0] == short[0]:
        raise ValueError("Expected a two-panel cap join")
    if raw.panels[name].endpoints[ref[1]][tip] != vertex:
        raise ValueError("Candidate endpoint differs from declared cap")
    e = copy.deepcopy(raw.edge(ref))
    start = e.pts[tip].copy()
    other = raw.edge(short if ref == long else long).length()

    def residual(scale):
        e.pts[tip] = start + scale * delta
        lengths = (e.length(), other) if ref == long else (other, e.length())
        return abs(lengths[0] / op[3] - lengths[1])

    if residual(0) <= tol_mm or residual(1) > tol_mm:
        return side
    lo, hi = 0.0, 1.0
    for _ in range(10):
        mid = (lo + hi) / 2
        if residual(mid) <= tol_mm:
            hi = mid
        else:
            lo = mid
    return name, vertex, tip, hi * delta, hi * magnitude, alignment


def variants():
    for mask in ("mixture", "known_damage"):
        for factor in ("mixture", "program"):
            for step in (
                "original",
                "decoded",
                "trim_1_5",
                "trim_2_75",
                "full_then_trim",
            ):
                yield mask, factor, step


def trial(raw, geo, labels, weights, keys, ratios, mask, active, step):
    if not active or not mask:
        return raw
    revised = dict(labels)
    selected = {keys[i] for i in mask}
    for i in mask:
        if ratios[i] >= 1 + GATHER_MIN:
            revised[keys[i]] = [[*labels[keys[i]][0][:3], ratios[i]]]
    options = [
        (k, opts)
        for k, opts in choices(
            raw,
            geo,
            revised,
            weights,
            10,
            with_keys=True,
            decoded_gate=step != "original",
        )
        if k in selected
    ]
    if step.startswith("trim") or step == "full_then_trim":
        tol = 1.5 if step == "trim_1_5" else 2.75
        amended = []
        for k, sides in options:
            altered = []
            for side in sides:
                clipped = trim_move(raw, revised[k][0], side, tol)
                if step == "full_then_trim":
                    altered.append(side)
                    if clipped[4] >= side[4] - 1e-8:
                        continue
                altered.append(clipped)
            amended.append((k, altered))
        options = amended
    return guarded_proposal(raw, options, revised, True)[0] if options else raw


def evaluate(r, c, dr, cut, net, weights, fit, baseline):
    kept = {}

    def preserve(n, q):
        if n in ("raw", "pristine"):
            kept[n] = q

    reference = evaluate_case(r, c, dr, cut, net, weights, fit, export=preserve)
    if baseline and reference != baseline:
        raise ValueError("Original staged trial changed")
    g = json.loads(r["geometry_text"])
    es = list(cap_edges(g).values())
    keys = [pair(*e) for e in es]
    truth = c["messages"][-1]["content"][0]["text"]
    raw, pristine = kept["raw"], kept["pristine"]
    _, graph = decode(truth, c["geometry_text"])
    valid, _ = valid_seams(raw, graph)
    clean_valid, _ = valid_seams(pristine, graph)
    broken = [k not in valid and k in clean_valid for k in keys]
    masks = selections(dr["scores"], cut, broken)
    labels = relations(json.dumps({"constraints": predict(net, g)}))
    declared = relations(truth)
    size = oriented_lengths(g)
    obs = [size[e][0] / size[e][1] for e in es]
    ratios = {
        "mixture": [
            posterior_factors(obs, i, fit)[0]["mixture_model"] for i in range(4)
        ],
        "program": [declared[k][0][3] for k in keys],
    }
    for e, k in zip(es, keys):
        if declared[k][0][:3] != ["gather", list(e[0]), list(e[1])]:
            raise ValueError("Different program operator")
    xy = samples(raw)
    clean = samples(pristine)
    steady = np.linalg.norm(xy - clean, axis=1) <= 1e-6
    cache = {}
    result = {}
    for mask, factor, step in variants():
        chosen = masks[mask]
        signature = (
            (tuple(chosen), tuple(ratios[factor][i] for i in chosen), step)
            if chosen and reference["active"]
            else ()
        )
        if signature not in cache:
            q = trial(
                raw,
                g,
                labels,
                weights,
                keys,
                ratios[factor],
                chosen,
                reference["active"],
                step,
            )
            final = valid_seams(q, graph)[0] if q is not raw else valid
            moved = np.linalg.norm(samples(q) - xy, axis=1)
            cache[signature] = {
                "recovered": [
                    i for i, k in enumerate(keys) if broken[i] and k in final
                ],
                "lost": len(valid - final),
                "untouched_over_1mm": int((moved[steady] > 1).sum()),
                "max_move_mm": float(moved.max()),
            }
        val = cache[signature]
        if (
            factor == "mixture"
            and step == "original"
            and any(v != reference["arms"][mask][k] for k, v in val.items())
        ):
            raise ValueError("Different reference geometry repair")
        result["/".join((mask, factor, step))] = val
    return {
        "id": dr["id"],
        "view": dr["view"],
        "broken": sum(broken),
        "asymmetry": dr["asymmetry"],
        "arms": result,
    }


def run(a):
    det = json.loads((a.detection / "results.json").read_text())
    reg = json.loads((a.detection / "registration.json").read_text())
    if (
        reg["fit"] != digest(a.fit)
        or reg["predictor"] != digest(a.archive / "paired.pt")
        or det["registration"] != digest(a.detection / "registration.json")
    ):
        raise ValueError("Different detection protocol")
    ids = sorted(json.loads(a.roster.read_text())["ids"])[: a.limit]
    selected = {(r["id"], r["view"]): r for r in det["rows"] if r["id"] in ids}
    if len(selected) != 3 * len(ids):
        raise ValueError("Missing selected designs")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "proposal": digest(Path(__file__).with_name("repair_single_endpoint.py")),
            "selection": digest(a.roster),
            "detection": det["registration"],
            "weights": digest(a.weights),
            "limit": a.limit,
            "arms": [list(t) for t in variants()],
            "budget_mm": 10,
            "positive_alignment": True,
        },
    )
    fit = json.loads(a.fit.read_text())
    weights, _ = load(a.weights)
    clean = selected_rows(a.clean, None, set(ids))
    net = held_out_models(
        a.archive, a.training_clean, {r["design_id"] for r in clean.values()}
    )["paired"]
    cases = {}
    for view, path in (("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad)):
        data = clean if view == "clean" else selected_rows(path, None, set(ids))
        for rid in ids:
            name = rid.split("__")[-1].split(":")[0] + "_" + view + ".json"
            file = a.out / name
            if not file.exists():
                base = (
                    json.loads((a.baseline / name).read_text()) if a.baseline else None
                )
                record_json(
                    file,
                    evaluate(
                        data[rid],
                        clean[rid],
                        selected[rid, view],
                        det["thresholds"],
                        net,
                        weights,
                        fit,
                        base,
                    ),
                )
            cases.setdefault(rid, {})[view] = json.loads(file.read_text())
    from calibrate_sleeve_repair_harm import statistics

    record_json(
        a.out / "summary.json",
        {"/".join(t): statistics(cases, "/".join(t)) for t in variants()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "detection",
        "roster",
        "fit",
        "weights",
        "archive",
        "training-clean",
        "clean",
        "sparse",
        "broad",
        "out",
    ):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
