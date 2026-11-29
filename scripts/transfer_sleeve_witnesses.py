"""Evaluate sleeve witness decisions on a separate frozen roster and two archived predictors."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from statistics import median

from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import oriented_lengths, view_identity
from learn_paired_panel_repairs import load
from prepare_recovered_drapes import record_json
from repair_with_contextual_amounts import bilateral
from route_gather_donor import moving_fraction
from sewable.core.constraints import GATHER_MIN


def cap_edges(obj):
    lengths = oriented_lengths(obj)
    group = {}
    for side in ("left", "right"):
        for half in ("f", "b"):
            names = (f"{side}_sleeve_{half}", f"{side}_{half}torso")
            hits = [e for e in lengths if (e[0][0], e[1][0]) == names]
            if len(hits) != 1:
                return {}
            group[side, half] = hits[0]
    return group


def policies(group, role, geom, predicted, models):
    edge = group[role]
    lengths = oriented_lengths(geom)
    labels = {e: predicted.get(pair(*e), []) for e in group.values()}
    base = labels[edge][0] if len(labels[edge]) == 1 else []
    out = {
        k: base
        for k in (
            "original",
            "median_other_three",
            "same_sleeve",
            "same_sleeve_four",
            "donor",
            "witnessed",
            "quiet_donor",
            "quiet_witnessed",
            "target_witnessed",
            "quiet_target_witnessed",
        )
    }
    sibling = group[role[0], "b" if role[1] == "f" else "f"]
    sl, ss = lengths[sibling]
    if (
        base[:3] == ["gather", list(edge[0]), list(edge[1])]
        and len(labels[sibling]) == 1
        and labels[sibling][0][:3] == ["gather", list(sibling[0]), list(sibling[1])]
        and ss > 0
        and sl / ss >= 1 + GATHER_MIN
    ):
        out["same_sleeve"] = [*base[:3], round(sl / ss, 4)]
    if any(
        len(rows) != 1 or rows[0][:3] != ["gather", list(e[0]), list(e[1])]
        for e, rows in labels.items()
    ):
        return out, None
    out["same_sleeve_four"] = out["same_sleeve"]
    peer = group["right" if role[0] == "left" else "left", role[1]]
    others = [lengths[e] for e in group.values() if e != edge]
    if all(b > 0 for _, b in others):
        shared = round(median(a / b for a, b in others), 4)
        if shared >= 1 + GATHER_MIN:
            out["median_other_three"] = [*base[:3], shared]
    x, y = lengths[peer]
    if y <= 0 or x / y < 1 + GATHER_MIN:
        return out, None
    ratio = round(x / y, 4)
    candidate = [*base[:3], ratio]
    witnesses = [e for e in group.values() if e not in (edge, peer)]
    before = sum(
        abs(lengths[e][0] / labels[e][0][3] - lengths[e][1]) <= 3 for e in witnesses
    )
    after = sum(abs(lengths[e][0] / ratio - lengths[e][1]) <= 3 for e in witnesses)
    target_before = sum(
        abs(lengths[e][0] / base[3] - lengths[e][1]) <= 3 for e in witnesses
    )
    quiet = edge in bilateral(geom, predicted, models)["quieter_peer"]
    out["donor"] = candidate
    if after > before:
        out["witnessed"] = candidate
    if after > target_before:
        out["target_witnessed"] = candidate
    if quiet:
        out["quiet_donor"] = candidate
        if after > before:
            out["quiet_witnessed"] = candidate
        if after > target_before:
            out["quiet_target_witnessed"] = candidate
    return out, {
        "before": before,
        "target_before": target_before,
        "after": after,
        "quieter": quiet,
    }


def held_out_models(archive, train_path, designs):
    import torch
    from learn_panel_seam_context import SeamNet

    torch.set_num_threads(1)
    nets = {}
    expected = None
    for name in ("paired", "invariant"):
        saved = torch.load(
            archive / (name + ".pt"), map_location="cpu", weights_only=True
        )
        meta = saved["protocol"]
        training = (meta["rows"], meta["sha256"][0])
        if meta["mode"] != name or (expected is not None and training != expected):
            raise ValueError("Different predictor training inputs")
        expected = training
        net = SeamNet(True).eval()
        net.load_state_dict(saved["weights"])
        nets[name] = net
    digest = hashlib.sha256()
    with train_path.open("rb") as rows:
        for line in islice(rows, expected[0]):
            digest.update(line)
            row = json.loads(line)
            if row["split"] != "train" or row["design_id"] in designs:
                raise ValueError("Predictor training overlap")
    if digest.hexdigest() != expected[1]:
        raise ValueError("Different training prefix")
    return nets


def run(a):
    roster_meta = json.loads((a.held_out or a.archive / "roster.json").read_text())
    ids = roster_meta["ids"]
    if a.held_out and "pairs" in roster_meta:
        expected = [
            rid
            for p in roster_meta["pairs"]
            for rid in (p["asymmetric"], p["symmetric"])
        ]
        if ids != expected or not ids:
            raise ValueError("Different paired registration")
    elif len(ids) != 500:
        raise ValueError("Expected 500 held-out targets")
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated held-out target")
    blocked = set().union(*(set(json.loads(f.read_text())["ids"]) for f in a.exclude))
    records = selected_rows(a.clean, None, set(ids) | blocked)
    designs = {records[r]["design_id"] for r in ids}
    models, meta = load(a.weights)
    if len(designs) != len(ids) or designs & (
        {records[r]["design_id"] for r in blocked} | set(meta["designs"])
    ):
        raise ValueError("Design overlap")
    roster = set(ids)
    clean = {rid: records[rid] for rid in ids}
    calibration = json.loads(a.calibration.read_text()) if a.calibration else None
    fit = json.loads(a.factor_model.read_text()) if a.factor_model else None
    if fit and designs & set(fit["designs"]):
        raise ValueError("Bilateral factor training overlap")
    if calibration and designs & {r["design"] for r in calibration["rows"]}:
        raise ValueError("Calibration overlap")
    if any(row["split"] != "val" for row in clean.values()):
        raise ValueError("Expected validation designs")
    if a.held_out and not a.training_clean:
        raise ValueError("Training records required to verify new roster")
    nets = held_out_models(a.archive, a.training_clean, designs) if a.held_out else {}
    summary = {}
    examples = []
    inputs = {}
    for view, src in (("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad)):
        data = clean if view == "clean" else selected_rows(src, None, roster)
        identity = view_identity(data)
        inputs[view] = identity
        for model in ("paired", "invariant"):
            predfile = a.archive / f"{view}_{model}.jsonl"
            if not nets and (
                json.loads((a.archive / f"{view}_{model}_input.json").read_text())
                != identity
            ):
                raise ValueError(f"Unmatched {view} geometry for {model}")
            preds = {} if nets else selected_rows(predfile, None, roster)
            name = view + "_" + model
            counts = Counter()
            for rid in ids:
                rec = clean[rid]
                truth = rec["messages"][-1]
                if truth != data[rid]["messages"][-1]:
                    raise ValueError("Program differs across views")
                pristine = json.loads(rec["geometry_text"])
                group = cap_edges(pristine)
                if not group:
                    continue
                geo = json.loads(data[rid]["geometry_text"])
                if group != cap_edges(geo):
                    raise ValueError("Changed sewing map")
                role = min(
                    group,
                    key=lambda k: hashlib.sha256(
                        json.dumps([rid, k]).encode()
                    ).digest(),
                )
                edge = group[role]
                graph = relations(truth["content"][0]["text"])
                reference = graph.get(pair(*edge), [])
                if len(reference) != 1:
                    continue
                truthrow = reference[0]
                if nets:
                    from learn_panel_seam_context import predict

                    labels = relations(
                        json.dumps({"constraints": predict(nets[model], geo)})
                    )
                else:
                    labels = relations(preds[rid]["text"])
                out, support = policies(group, role, geo, labels, models)
                p_asymmetric = None
                omitted_probability = None
                if fit:
                    from fit_bilateral_sleeve_factors import (
                        OMITTED_ARMS,
                        omitted_factors,
                        posterior_factors,
                    )

                    base = out["original"]
                    factor_arms = (
                        "shared_model",
                        "separate_model",
                        "mixture_model",
                        "median_all_four",
                        "median_target_side",
                    )
                    out.update({arm: base for arm in factor_arms})
                    if a.omit_target:
                        out.update({arm: base for arm in OMITTED_ARMS})
                    sizes = oriented_lengths(geo)
                    directed = [labels.get(pair(*e), []) for e in group.values()]
                    if all(
                        len(rows) == 1
                        and rows[0][:3] == ["gather", list(e[0]), list(e[1])]
                        and min(sizes[e]) > 0
                        for rows, e in zip(directed, group.values())
                    ):
                        index = list(group).index(role)
                        observed = [sizes[e][0] / sizes[e][1] for e in group.values()]
                        candidates, p_asymmetric = posterior_factors(
                            observed, index, fit
                        )
                        candidates["median_all_four"] = round(median(observed), 4)
                        if a.omit_target:
                            omitted, omitted_probability = omitted_factors(
                                observed, index, fit
                            )
                            candidates.update(omitted)
                        start = 2 * (index // 2)
                        candidates["median_target_side"] = round(
                            median(observed[start : start + 2]), 4
                        )
                        for arm, factor in candidates.items():
                            if factor >= 1 + GATHER_MIN:
                                out[arm] = [*base[:3], factor]
                route = None
                if calibration:
                    risk = moving_fraction(geo, models)
                    route = (
                        "same_sleeve"
                        if risk is not None and risk <= calibration["threshold"]
                        else "quiet_target_witnessed"
                    )
                    out["motion_routed"] = out[route]
                long, short = oriented_lengths(geo)[edge]
                out["length"] = length_relation(*map(list, edge), long, short)
                counts["targets"] += 1
                if truthrow[:3] != ["gather", list(edge[0]), list(edge[1])]:
                    if truthrow[0] != "gather":
                        counts["non_gather"] += 1
                        for arm, guess in out.items():
                            counts[arm + "_false_gather"] += bool(
                                guess and guess[0] == "gather"
                            )
                    continue
                x, y = oriented_lengths(pristine)[edge]
                r = truthrow[3]
                if abs(x / r - y) > 3:
                    continue
                peer = group["right" if role[0] == "left" else "left", role[1]]
                opposite = graph.get(pair(*peer), [])
                structure = "different_operator"
                if len(opposite) == 1 and opposite[0][:3] == [
                    "gather",
                    list(peer[0]),
                    list(peer[1]),
                ]:
                    other = opposite[0][3]
                    if other == r:
                        structure = "same_factor"
                    else:
                        structure = (
                            "different_over_3mm"
                            if abs(y * r / other - y) > 3
                            else "different_within_3mm"
                        )
                counts["clean_valid_gather"] += 1
                broken = abs(long / r - short) > 3
                counts["broken"] += broken
                counts["witness_available"] += support is not None
                scores = {
                    arm: bool(
                        guess
                        and guess[:3] == truthrow[:3]
                        and abs(y * r / guess[3] - y) <= 3
                    )
                    for arm, guess in out.items()
                }
                for arm, ok in scores.items():
                    counts[arm + "_pass"] += ok
                    counts[arm + "_gain"] += ok and not scores["original"]
                    counts[arm + "_loss"] += scores["original"] and not ok
                    if broken:
                        counts[arm + "_broken_pass"] += ok
                examples.append(
                    {
                        "id": rid,
                        "view": view,
                        "model": model,
                        "edge": list(map(list, edge)),
                        "broken": broken,
                        "program_across_sides": structure,
                        "p_asymmetric": p_asymmetric,
                        **(
                            {"omitted_asymmetry_probability": omitted_probability}
                            if a.omit_target
                            else {}
                        ),
                        "route": route,
                        "support": support,
                        "scores": scores,
                    }
                )
            summary[name] = dict(counts)
    record_json(
        a.out,
        {
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "inputs": inputs,
            "n_designs": len(ids),
            "factor_model": (
                hashlib.sha256(a.factor_model.read_bytes()).hexdigest()
                if a.factor_model
                else None
            ),
            "calibration": (
                hashlib.sha256(a.calibration.read_bytes()).hexdigest()
                if a.calibration
                else None
            ),
            "roster": hashlib.sha256(
                (a.held_out or a.archive / "roster.json").read_bytes()
            ).hexdigest(),
            "weights": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
            "predictors": {
                name: hashlib.sha256(
                    (a.archive / (name + ".pt")).read_bytes()
                ).hexdigest()
                for name in ("paired", "invariant")
            },
            "summary": summary,
            "traces": examples,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clean", "sparse", "broad", "archive", "weights", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--exclude", type=Path, action="append", required=True)
    p.add_argument("--held-out", type=Path)
    p.add_argument("--training-clean", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--factor-model", type=Path)
    p.add_argument("--omit-target", action="store_true")
    run(p.parse_args())
