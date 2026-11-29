"""Locate erroneous sleeve joins without a supplied target; score against decoded CAD."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from fit_bilateral_sleeve_factors import factor_densities
from infer_shared_construction_factors import oriented_lengths
from learn_panel_seam_context import predict
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from transfer_sleeve_witnesses import cap_edges, held_out_models

METHODS = ("original", "same_sleeve", "other_three", "mixture", "withheld_mixture")


def predict_damage(lengths, predicted, fit):
    obs = np.array([long / short for long, short in lengths])
    scores = {name: [] for name in METHODS}
    for i, (long, short) in enumerate(lengths):
        for name, factor in (
            ("original", predicted[i]),
            ("same_sleeve", obs[i ^ 1]),
            ("other_three", np.median(np.delete(obs, i))),
        ):
            scores[name].append(float(abs(long / factor - short)))
        for name, omit in (("mixture", False), ("withheld_mixture", True)):
            grid, _, _, density = factor_densities(obs, i, fit, omit_target=omit)
            total = density.sum()
            if not np.isfinite(total) or total <= 0:
                raise ValueError("Degenerate localization posterior")
            broken = np.abs(long / np.exp(grid) - short) > 3
            scores[name].append(float(density[broken].sum() / total))
    return scores


def thresholds(rows):
    # Strictly above the order statistic keeps at most 5% of valid calibration
    # segments positive, including ties. Abstention never contributes a flag.
    cut = {}
    for name in METHODS:
        valid = sorted(
            score
            for r in rows
            if r["scores"]
            for score, eligible, broken in zip(
                r["scores"][name], r["eligible"], r["broken"]
            )
            if eligible and not broken
        )
        if not valid:
            raise ValueError("Empty valid calibration set")
        cut[name] = valid[-1 - len(valid) // 20]
    return cut


def evaluate(rows, cut):
    results = {}
    for name, threshold in cut.items():
        counts = dict(
            designs=len(rows),
            abstained=0,
            eligible=0,
            tp=0,
            fp=0,
            tn=0,
            fn=0,
            exact=0,
            damaged_designs=0,
            exact_damaged=0,
            flagged_clean_designs=0,
            intact_designs=0,
        )
        for row in rows:
            eligible = np.array(row["eligible"])
            truth = np.array(row["broken"])[eligible]
            if not truth.size:
                continue
            flags = np.zeros_like(truth)
            if row["scores"]:
                flags = np.array(row["scores"][name])[eligible] > threshold
            else:
                counts["abstained"] += 1
            counts["eligible"] += len(truth)
            for key, mask in (
                ("tp", truth & flags),
                ("fp", ~truth & flags),
                ("tn", ~truth & ~flags),
                ("fn", truth & ~flags),
            ):
                counts[key] += int(mask.sum())
            exact = np.array_equal(truth, flags)
            counts["exact"] += int(exact)
            if truth.any():
                counts["damaged_designs"] += 1
                counts["exact_damaged"] += int(exact)
            else:
                counts["intact_designs"] += 1
                counts["flagged_clean_designs"] += int(flags.any())
        results[name] = counts
    return results


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(a):
    cohorts = {}
    sets = {}
    frozen = {}
    for name, path in (("calibration", a.calibration), ("test", a.test)):
        audit = json.loads(path.read_text())
        if audit["fit"] != digest(a.fit):
            raise ValueError("Mismatched fit")
        entries = [r for r in audit["rows"] if r["view"] == "clean"]
        if len({r["design"] for r in entries}) != len(entries):
            raise ValueError("Duplicate calibration or test design")
        sets[name] = {r["design"] for r in entries}
        entries.sort(key=lambda r: r["id"])
        for r in entries[: a.limit]:
            cohorts[r["id"]] = name
        for r in audit["rows"]:
            if r["id"] in cohorts and cohorts[r["id"]] == name:
                frozen[r["id"], r["view"]] = r
    if sets["calibration"] & sets["test"]:
        raise ValueError("Overlapping design cohorts")
    fit = json.loads(a.fit.read_text())
    if set(fit["designs"]) & (sets["calibration"] | sets["test"]):
        raise ValueError("Training overlaps evaluation")
    net = held_out_models(
        a.archive, a.training_clean, sets["calibration"] | sets["test"]
    )["paired"]
    protocol = {
        "source": digest(Path(__file__)),
        "fit": digest(a.fit),
        "predictor": digest(a.archive / "paired.pt"),
        "calibration": digest(a.calibration),
        "test": digest(a.test),
        "factor_source": digest(
            Path(__file__).with_name("fit_bilateral_sleeve_factors.py")
        ),
        "valid_edge_false_positive_budget": 0.05,
        "endpoint": "exact damaged set among initially valid decoded sleeve joins",
        "methods": list(METHODS),
        "limit": a.limit,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "registration.json", protocol)
    sources = (("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad))
    ids = set(cohorts)
    clean = selected_rows(a.clean, None, ids)
    pristine = {}
    rows = []
    for view, source in sources:
        data = clean if view == "clean" else selected_rows(source, None, ids)
        for rid, r in data.items():
            old = frozen[rid, view]
            if (
                r["design_id"] != old["design"]
                or r["messages"][-1] != clean[rid]["messages"][-1]
            ):
                raise ValueError("Unmatched design or program")
            g = json.loads(r["geometry_text"])
            group = cap_edges(g)
            if len(group) != 4 or group != cap_edges(
                json.loads(clean[rid]["geometry_text"])
            ):
                raise ValueError("Different cap topology")
            edges = list(group.values())
            sizes = oriented_lengths(g)
            labels = relations(json.dumps({"constraints": predict(net, g)}))
            operators = [labels.get(pair(*e), []) for e in edges]
            available = all(
                len(cons) == 1 and cons[0][:3] == ["gather", list(e[0]), list(e[1])]
                for e, cons in zip(edges, operators)
            )
            if available != old["available"]:
                raise ValueError("Different model mask from frozen audit")
            scores = (
                predict_damage(
                    [sizes[e] for e in edges], [c[0][3] for c in operators], fit
                )
                if available
                else {}
            )
            # Ground truth only enters after scores and abstentions are fixed.
            cad, graph = decode(
                r["messages"][-1]["content"][0]["text"], r["geometry_text"]
            )
            valid, _ = valid_seams(cad, graph)
            if view == "clean":
                pristine[rid] = valid
            rows.append(
                {
                    "id": rid,
                    "design": old["design"],
                    "cohort": cohorts[rid],
                    "view": view,
                    "asymmetry": old["asymmetry"],
                    "edges": edges,
                    "eligible": [pair(*e) in pristine[rid] for e in edges],
                    "broken": [pair(*e) not in valid for e in edges],
                    "scores": scores,
                }
            )
    cut = thresholds([r for r in rows if r["cohort"] == "calibration"])
    summary = {}
    for view, _ in sources:
        for scope in ("all", "asymmetric", "symmetric"):
            sub = [
                r
                for r in rows
                if r["cohort"] == "test"
                and r["view"] == view
                and (scope == "all" or r["asymmetry"] == (scope == "asymmetric"))
            ]
            summary[view + "_" + scope] = evaluate(sub, cut)
    record_json(
        a.out / "results.json",
        {
            "registration": digest(a.out / "registration.json"),
            "thresholds": cut,
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "calibration",
        "test",
        "fit",
        "archive",
        "training-clean",
        "clean",
        "sparse",
        "broad",
        "out",
    ):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
