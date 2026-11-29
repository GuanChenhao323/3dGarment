"""Native gathered design versus a plain design damaged with the very same sleeve geometry."""

import argparse
import copy
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair
from infer_shared_construction_factors import oriented_lengths
from learn_panel_seam_context import predict
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from replay_native_gather_edits import topology
from transfer_sleeve_witnesses import cap_edges, held_out_models
from sewable.gen.schema import constraints_text, geometry_text
from sewable.harvest.reinstantiate import harvest_design


def canonical(p, placement=True):
    return json.loads(
        geometry_text(p, stitch_lengths=True, include_placement=placement)
    )


def labels(net, geo, e):
    lens = oriented_lengths(geo)
    caps = cap_edges(geo)
    other = [lens[t][0] / lens[t][1] for t in caps.values() if t != e]
    sibling = lens[caps["left", "b"]]
    model = relations(json.dumps({"constraints": predict(net, geo)}))[pair(*e)]
    return {
        "paired": model[0][0] if len(model) == 1 else "missing",
        "length": length_relation(*e, *lens[e])[0],
        "other_three": "gather" if np.median(other) > 1.1 else "seam_equal",
        "same_side": "gather" if sibling[0] / sibling[1] > 1.1 else "seam_equal",
    }


def declared(p, gr, e):
    c = relations(constraints_text(p, gr))[pair(*e)]
    return c[0] if len(c) == 1 else []


def case(gid, dataset, net):
    batch, body, sid = gid.split("__")
    d = dataset / batch / body / sid
    params = d / (sid + "_design_params.yaml")
    bp = d / (sid + "_body_measurements.yaml")
    des = yaml.safe_load(params.read_text())["design"]
    result = {
        "id": gid,
        "inputs": [digest(p) for p in (params, bp)],
        "cases": [],
        "excluded": {},
    }

    def draft(right, left):
        seed = int(hashlib.sha256(gid.encode()).hexdigest()[:8], 16)
        random.seed(seed)
        np.random.seed(seed)
        new = copy.deepcopy(des)
        new["sleeve"]["connect_ruffle"]["v"] = right
        new["left"]["sleeve"]["connect_ruffle"]["v"] = left
        return harvest_design(
            new, bp, name=sid, pygarment="pygarment", fill_uncovered=False
        )

    plain, pg = draft(1.0, 1.0)
    pg0 = canonical(plain)
    target = cap_edges(pg0).get(("left", "f"))
    if not target or declared(plain, pg, target)[:1] != ["seam_equal"]:
        result["excluded"]["all"] = "plain target type"
        return result
    base_lengths = oriented_lengths(pg0)[target]
    if abs(base_lengths[0] - base_lengths[1]) > 3:
        result["excluded"]["all"] = "plain target already fails"
        return result
    for condition, right, left in (("bilateral", 1.2, 1.2), ("unilateral", 1.0, 1.2)):
        if condition == "unilateral" and not des["left"]["enable_asym"]["v"]:
            result["excluded"][condition] = "native asymmetric controls disabled"
            continue
        gathered, gg = draft(right, left)
        doc = canonical(gathered)
        c = declared(gathered, gg, target)
        if (
            topology(plain) != topology(gathered)
            or not c
            or c[0] != "gather"
            or tuple(c[1]) != target[0]
            or abs(c[3] - 1.2) > 1e-4
        ):
            result["excluded"][condition] = "topology or declared intervention"
            continue
        long, short = oriented_lengths(doc)[target]
        if short != base_lengths[1]:
            result["excluded"][
                condition
            ] = "torso sewing-line length changed in native redraft"
            continue
        if abs(long / 1.2 - short) > 3 or abs(long - short) <= 3:
            result["excluded"][
                condition
            ] = "gather consistency or insufficient discrepancy"
            continue
        positive = labels(net, doc, target)
        sleeves = [e[0][0] for e in cap_edges(doc).values()]
        for mask in ("one_half", "one_side", "all_caps"):
            names = [
                s
                for s in sleeves
                if mask == "all_caps"
                or (mask == "one_side" and s.startswith("left_"))
                or s == target[0][0]
            ]
            bad = plain.copy()
            for name in names:
                # Transplant only the flat cut, retaining the originally intended placement.
                repl = gathered.panels[name].copy()
                repl.placement = copy.deepcopy(plain.panels[name].placement)
                bad.panels[name] = repl
            observed = canonical(bad)
            if oriented_lengths(observed)[target] != (long, short):
                raise ValueError("Pair lost its matched sewing-line lengths")
            negative = labels(net, observed, target)
            result["cases"].append(
                {
                    "condition": condition,
                    "mask": mask,
                    "same_input": doc == observed,
                    "same_flat_input": canonical(gathered, False)
                    == canonical(bad, False),
                    "positive": positive,
                    "negative": negative,
                    "lengths": [long, short],
                    "valid_gather_residual_mm": abs(long / 1.2 - short),
                    "broken_equal_residual_mm": abs(long - short),
                }
            )
    return result


def run(a):
    roster = json.loads(a.roster.read_text())
    det = json.loads((a.detection / "results.json").read_text())
    matched = {r["id"].split(":")[0]: r["design"] for r in det["rows"]}

    def rank(s):
        return hashlib.sha256(s.encode()).hexdigest()

    original = {r.split(":")[0] for r in roster["ids"]}
    ids = sorted(original, key=rank)
    if a.confirmation or a.second_confirmation or a.third_confirmation or a.confirmation_block is not None:
        pool = {
            r["id"].split(":")[0] for r in det["rows"] if r["cohort"] == "test"
        } - original
        block = a.confirmation_block
        if block is None:
            block = 2 if a.third_confirmation else int(a.second_confirmation)
        start = 50 * block
        ids = sorted(pool, key=rank)[start : start + 50]
    elif a.asymmetric_replication:
        pool = {
            r["id"].split(":")[0]
            for r in det["rows"]
            if r["cohort"] == "calibration" and r["asymmetry"]
        } - original
        ids = sorted(pool, key=rank)
    ids = ids[: a.limit]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate design")
    net = held_out_models(a.archive, a.training_clean, {matched[i] for i in ids})[
        "paired"
    ]
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "roster": digest(a.roster),
            "detection": digest(a.detection / "results.json"),
            "source": digest(Path(__file__)),
            "predictor": digest(a.archive / "paired.pt"),
            "ids": ids,
            "confirmation": a.confirmation,
            "second_confirmation": a.second_confirmation,
            "third_confirmation": a.third_confirmation,
            "confirmation_block": a.confirmation_block,
            "asymmetric_replication": a.asymmetric_replication,
            "native_source": digest(a.native / "assets/garment_programs/sleeves.py"),
            "factor": 1.2,
            "endpoint": "correct program class on both the intentional gather and damaged equal join; same left front sleeve and torso lengths",
        },
    )
    agg = {}
    exc = Counter()
    for gid in ids:
        file = a.out / (gid.split("__")[-1] + ".json")
        if not file.exists():
            record_json(file, case(gid, a.dataset, net))
        rec = json.loads(file.read_text())
        exc.update(rec["excluded"].values())
        for r in rec["cases"]:
            s = agg.setdefault(r["condition"] + "/" + r["mask"], Counter())
            s.update(
                {
                    "pairs": 1,
                    "same_input": int(r["same_input"]),
                    "same_flat_input": int(r["same_flat_input"]),
                }
            )
            for name, p in r["positive"].items():
                s[name + "_both"] += int(
                    p == "gather" and r["negative"][name] == "seam_equal"
                )
                s[name + "_positive"] += int(p == "gather")
                s[name + "_negative"] += int(r["negative"][name] == "seam_equal")
    record_json(
        a.out / "summary.json", {"designs": len(ids), "groups": agg, "exclusions": exc}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "roster",
        "detection",
        "native",
        "dataset",
        "archive",
        "training-clean",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    cohort = p.add_mutually_exclusive_group()
    cohort.add_argument("--confirmation", action="store_true")
    cohort.add_argument("--second-confirmation", action="store_true")
    cohort.add_argument("--third-confirmation", action="store_true")
    cohort.add_argument("--confirmation-block", type=int, choices=range(3, 9),
                        help="Zero-based disjoint block of 50 further hash-ranked test donors")
    cohort.add_argument("--asymmetric-replication", action="store_true")
    run(p.parse_args())
