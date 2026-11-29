"""Test blind cap selection under one fixed bilateral CAD repair operator."""

import argparse
import json
from pathlib import Path

import numpy as np

from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from fit_bilateral_sleeve_factors import posterior_factors
from infer_shared_construction_factors import oriented_lengths
from learn_paired_panel_repairs import implicated_edges, load, proposed
from learn_panel_seam_context import predict
from localize_sleeve_damage import METHODS, digest, predict_damage
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from repair_single_endpoint import choices, guarded_proposal
from score_repair_geometry import samples
from sewable.core.constraints import GATHER_MIN
from transfer_sleeve_witnesses import cap_edges, held_out_models

ARMS = ("untreated", "all_four", *METHODS, "known_damage")


def selections(scores, thresholds, broken):
    flags = {
        name: tuple(
            i
            for i, score in enumerate(scores.get(name, []))
            if score > thresholds[name]
        )
        for name in METHODS
    }
    flags["untreated"] = ()
    flags["all_four"] = tuple(range(4)) if scores else ()
    # Diagnostic upper reference for selection only. It uses the same solver.
    flags["known_damage"] = (
        tuple(i for i, flag in enumerate(broken) if flag) if scores else ()
    )
    return flags


def solve(raw, geometry, labels, weights, keys, factors, selected, active):
    if not active or not selected:
        return raw
    revised = dict(labels)
    for i in selected:
        op = labels[keys[i]][0]
        if factors[i] >= 1 + GATHER_MIN:
            revised[keys[i]] = [[*op[:3], factors[i]]]
    targets = {keys[i] for i in selected}
    options = [
        c
        for c in choices(raw, geometry, revised, weights, 10, with_keys=True)
        if c[0] in targets
    ]
    return guarded_proposal(raw, options, revised, True)[0] if options else raw


def evaluate_case(
    r,
    cleanrow,
    row,
    cut,
    net,
    weights,
    fit,
    extra_cuts=None,
    export=None,
    factor_overrides=None,
):
    cad = r["geometry_text"]
    geo = json.loads(cad)
    edges = list(cap_edges(geo).values())
    keys = [pair(*edge) for edge in edges]
    if [[list(a), list(b)] for a, b in edges] != row["edges"] or r["design_id"] != row[
        "design"
    ]:
        raise ValueError("Mismatched detector input")
    pred = predict(net, geo)
    predtext = json.dumps({"constraints": pred, "quantities": []})
    labels = relations(predtext)
    operators = [labels.get(k, []) for k in keys]
    available = all(
        len(c) == 1 and c[0][:3] == ["gather", list(e[0]), list(e[1])]
        for c, e in zip(operators, edges)
    )
    if available != bool(row["scores"]):
        raise ValueError("Different predicted gather coverage")
    factors = []
    if available:
        lengths = oriented_lengths(geo)
        sizes = [lengths[e] for e in edges]
        scoring = predict_damage(sizes, [c[0][3] for c in operators], fit)
        if any(
            not np.allclose(scoring[n], row["scores"][n], atol=1e-12, rtol=0)
            for n in METHODS
        ):
            raise ValueError("Different blind detector scores")
        obs = [long / short for long, short in sizes]
        factors = [posterior_factors(obs, i, fit)[0]["mixture_model"] for i in range(4)]
    truth = cleanrow["messages"][-1]["content"][0]["text"]
    if cleanrow["messages"][-1] != r["messages"][-1]:
        raise ValueError("Different garment program")
    pristine, graph = decode(truth, cleanrow["geometry_text"])
    rawref, _ = decode(truth, cad)
    pv, _ = valid_seams(pristine, graph)
    dv, _ = valid_seams(rawref, graph)
    broken = [k in pv and k not in dv for k in keys]
    if [k in pv for k in keys] != row["eligible"] or [k not in dv for k in keys] != row[
        "broken"
    ]:
        raise ValueError("Different decoded baseline")
    try:
        raw, _ = decode(predtext, cad)
        proposal, _ = proposed(
            raw, geo, {}, weights, "geometry", implicated_edges(geo, labels)
        )
        active = np.linalg.norm(samples(proposal) - samples(raw), axis=1).max() > 1
        parse_failure = None
    except ValueError as exc:
        raw = rawref
        active = False
        parse_failure = str(exc)
    before = samples(raw)
    reference = samples(pristine)
    if not np.array_equal(before, samples(rawref)):
        raise ValueError("Predicted decoder changed the baseline")
    steady = np.linalg.norm(before - reference, axis=1) <= 1e-6
    masks = selections(row["scores"], cut, broken)
    for arm, (method, threshold) in (extra_cuts or {}).items():
        masks[arm] = tuple(
            i
            for i, score in enumerate(row["scores"].get(method, []))
            if score > threshold
        )
    outcomes = {}
    cache = {}
    patterns = {}
    if export:
        export("pristine", pristine)
        export("raw", raw)
    for name in (*ARMS, *(extra_cuts or {}), *(factor_overrides or {})):
        mask_name, estimates = (factor_overrides or {}).get(name, (name, factors))
        selected = masks[mask_name]
        signature = (selected, tuple(estimates[i] for i in selected))
        if signature not in cache:
            q = solve(raw, geo, labels, weights, keys, estimates, selected, active)
            if export:
                patterns[signature] = q
            final, _ = valid_seams(q, graph) if q is not raw else (dv, None)
            moved = np.linalg.norm(samples(q) - before, axis=1)
            cache[signature] = {
                "recovered": [
                    i for i, k in enumerate(keys) if broken[i] and k in final
                ],
                "lost": len(dv - final),
                "untouched_over_1mm": int((moved[steady] > 1).sum()),
                "max_move_mm": float(moved.max()),
            }
        outcomes[name] = {"selected": list(selected), **cache[signature]}
        if export:
            export(name, patterns[signature])
    return {
        "id": row["id"],
        "view": row["view"],
        "asymmetry": row["asymmetry"],
        "broken": sum(broken),
        "active": bool(active),
        "parse_failure": parse_failure,
        "arms": outcomes,
    }


def summary(rows):
    clean = {r["id"]: r for r in rows if r["view"] == "clean"}
    output = {}
    for view in ("clean", "sparse", "broad"):
        cases = [r for r in rows if r["view"] == view]
        output[view] = {}
        for name in ARMS:
            counts = dict(
                designs=len(cases),
                broken=sum(r["broken"] for r in cases),
                damaged_designs=sum(bool(r["broken"]) for r in cases),
                recovered=0,
                lost=0,
                clean_preserved=0,
                strict_all=0,
                strict_any=0,
            )
            for r in cases:
                m = r["arms"][name]
                c = clean[r["id"]]["arms"][name]
                pristine_ok = not c["lost"] and not c["untouched_over_1mm"]
                strict = pristine_ok and not m["lost"] and not m["untouched_over_1mm"]
                n = len(m["recovered"])
                counts["recovered"] += n
                counts["lost"] += m["lost"]
                counts["clean_preserved"] += int(pristine_ok)
                counts["strict_all"] += int(
                    bool(r["broken"]) and n == r["broken"] and strict
                )
                counts["strict_any"] += int(bool(n) and strict)
            output[view][name] = counts
    return output


def run(a):
    roster = json.loads(a.roster.read_text())
    ids = set(sorted(roster["ids"])[: a.limit])
    det = json.loads((a.detection / "results.json").read_text())
    protocol = json.loads((a.detection / "registration.json").read_text())
    if (
        det["registration"] != digest(a.detection / "registration.json")
        or protocol["fit"] != digest(a.fit)
        or protocol["predictor"] != digest(a.archive / "paired.pt")
        or protocol["limit"] is not None
        or protocol["source"]
        != digest(Path(__file__).with_name("localize_sleeve_damage.py"))
        or protocol["factor_source"]
        != digest(Path(__file__).with_name("fit_bilateral_sleeve_factors.py"))
    ):
        raise ValueError("Different detector registration")
    rows = {
        (r["id"], r["view"]): r
        for r in det["rows"]
        if r["cohort"] == "test" and r["id"] in ids
    }
    if len(rows) != 3 * len(ids):
        raise ValueError("Incomplete held-out detector predictions")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "detector": det["registration"],
            "thresholds": det["thresholds"],
            "source": digest(Path(__file__)),
            "weights": digest(a.weights),
            "roster": digest(a.roster),
            "arms": list(ARMS),
            "limit": a.limit,
        },
    )
    fit = json.loads(a.fit.read_text())
    weights, _ = load(a.weights)
    clean = selected_rows(a.clean, None, ids)
    net = held_out_models(
        a.archive, a.training_clean, {r["design_id"] for r in clean.values()}
    )["paired"]
    outcomes = []
    for view, source in (("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad)):
        data = clean if view == "clean" else selected_rows(source, None, ids)
        for rid, r in data.items():
            out = a.out / (rid.split("__")[-1].split(":")[0] + "_" + view + ".json")
            if not out.exists():
                record_json(
                    out,
                    evaluate_case(
                        r,
                        clean[rid],
                        rows[rid, view],
                        det["thresholds"],
                        net,
                        weights,
                        fit,
                    ),
                )
            result = json.loads(out.read_text())
            if (result["id"], result["view"]) != (rid, view):
                raise ValueError("Different cached design")
            outcomes.append(result)
    record_json(a.out / "summary.json", summary(outcomes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "roster",
        "detection",
        "fit",
        "archive",
        "weights",
        "training-clean",
        "clean",
        "sparse",
        "broad",
        "out",
    ):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
