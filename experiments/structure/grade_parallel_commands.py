"""Independently grade paired donor interventions and compare archived prefix continuation."""

import argparse
import json
from pathlib import Path

import grade_stitch_addresses as grader
import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest
from seam_fragments import signature

from experiments.structure import parallel_commands as pred
from experiments.structure import reader_coverage as rc

store = pred.store
src = pred.src
STUDY = "grade_parallel_commands"
ARCHIVES = {
    pred.STUDY: "e562fc840fbf8533ac5b26292691073cdf7c8a08e6add4794c64bb351b2dcfb1",
    "protection_transfer": "762c6bede10871bc642e6f7b1a4f5c2220cbec95d16839b8ec59e3477180fa4d",
    "grade_protection_transfer": "fc3df2ea6cbbd522bc16553240e05056879d08174f17eb62bb737e67607405d7",
    "fidelity_survival": "9f240316724a91c914c087e3ed9015a04aad39070b07f83f1fe20c34dc9c6d3a",
}
PASS = ("t2", "strict", "verified", "joint", "full_rule")
METRICS = (*PASS, "correct", "iou_ppm", "f1_ppm")
ARMS = (*pred.MODES, "lookup", "independent", "continued")
BINS = ("rejected", "missing", "partial", "full")


def select(x):
    return {k: x[k] for k in METRICS}


def compare(text, draw, grade, proposal, plan, continued, ref):
    base = grade["results"]["geometry_procedure"]
    g = draw["drawings"]["geometry"]
    scores = {
        "lookup": select(base),
        "independent": select(grade["results"]["program_emitted"]),
    }
    info = dict.fromkeys(
        (
            "count",
            "overlap",
            "transfer",
            "placebo",
            "different",
            "shared_diff",
            "fallback_diff",
            "kind_diff",
            "direction_diff",
            "value_diff",
        ),
        0,
    )
    if proposal is None:
        if not base["generation_rejected"] or plan or continued:
            raise ValueError("Invalid rejection")
        scores.update({k: select(base) for k in (*pred.MODES, "continued")})
        return {"bin": "rejected", "info": info, "scores": scores}
    links = grade["proof"]["geometry"]["initial"]
    n = proposal["count"]
    hit = proposal["overlap"]
    bucket = "full" if hit == n and n else "partial" if hit else "missing"
    info.update(count=n, overlap=hit)
    orig = pred.unwrap(g, "procedure")
    cache = {"original": orig}
    for k in pred.MODES:
        a = proposal["arms"][k]
        info[k] = a["changed"]
        s = a["solution"]
        cache[k] = cache[s["reuse"]] if "reuse" in s else s
    gt = grader.reference(ref)
    proof = {}
    if info["transfer"] or info["placebo"]:
        # Use two named slots of the original grader. Their lookup hit counts
        # are not outcomes here. Both policies use the same execution checks.
        bundle = {
            "equal": pred.unwrap(g, "equal"),
            "length": cache["placebo"],
            "procedure": cache["transfer"],
        }
        rows, proof = grader.assess(
            text["geometry"], "geometry", {**g, "variants": bundle}, gt
        )
        if src.compact(proof["initial"]) != src.compact(links) or select(
            rows["equal"]
        ) != select(grade["results"]["geometry_equal"]):
            raise ValueError("Different fixed map or grader")
        for k, slot in zip(pred.MODES, ("procedure", "length"), strict=True):
            scores[k] = select(rows[slot])
            if not info[k] and scores[k] != scores["lookup"]:
                raise ValueError("Changed identical input")
    else:
        scores.update({k: select(base) for k in pred.MODES})
    c = plan["projection"]["operations"]
    h = text["geometry"]
    if rc.score(continued["procedure"]["full"], base["complete"]) != rc.original(base):
        raise ValueError("Changed prefix control")
    m = rc.score(continued["continued"]["full"], base["complete"])
    f = grader.score(grader.expected(*gt), json.loads(h)["stitches"], c, links)["all"]
    scores["continued"] = {
        **dict(zip(PASS[:4], m[:4], strict=True)),
        "full_rule": f["full_rule"],
        "correct": f["three"],
        "iou_ppm": round(1e6 * m[4]),
        "f1_ppm": round(1e6 * m[5]),
    }
    a = pred.indexed(h, cache["transfer"]["operations"])
    b = pred.indexed(h, c)
    shared = set()
    if proposal["valid"]:
        donor = pred.unwrap(draw["drawings"]["program"], "emitted")
        shared = a.keys() & pred.indexed(text["program"], donor["operations"]).keys()
    if len(shared) != hit or a.keys() != b.keys():
        raise ValueError("Address drift")
    for key, x in a.items():
        y = b[key]
        if x[0] != y[0]:
            diff = "kind_diff"
        elif x[0] == "seam_equal":
            continue
        elif x[1] != y[1]:
            diff = "direction_diff"
        elif x[3] != y[3]:
            diff = "value_diff"
        else:
            continue
        info[diff] += 1
        info["shared_diff" if key in shared else "fallback_diff"] += 1
        info["different"] += 1
    if not info["different"] and scores["transfer"] != scores["continued"]:
        raise ValueError("Equal commands but different outcomes")
    return {"bin": bucket, "info": info, "scores": scores, "proof": proof}


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Cohort")
    totals = []
    for arm in ARMS:
        t = {"method": arm, "n": len(rows)}
        for k in METRICS:
            vals = [r["scores"][arm][k] for r in rows]
            t[k] = round(sum(vals) / len(rows)) if k.endswith("_ppm") else sum(vals)
        if t["joint"] > min(t["full_rule"], t["verified"]):
            raise ValueError("Joint")
        totals.append(t)
    pairs = []
    mat = []
    for arm in ARMS[1:]:
        for k in PASS:
            diff = np.array(
                [
                    int(r["scores"]["transfer"][k]) - int(r["scores"][arm][k])
                    for r in rows
                ]
            )
            pairs.append(
                {
                    "control": arm,
                    "metric": k,
                    "gain": int(sum(diff > 0)),
                    "loss": int(sum(diff < 0)),
                }
            )
            mat.append(diff)
    for x, t in zip(
        pairs, cluster([r["group"] for r in rows], np.column_stack(mat)), strict=True
    ):
        if t["groups"] != 325:
            raise ValueError("Group drift")
        x.update({k: t[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")})
    bins = []
    for name in BINS:
        for label, y, z in (
            ("both", 1, 1),
            ("gain", 1, 0),
            ("loss", 0, 1),
            ("neither", 0, 0),
        ):
            sub = [
                r
                for r in rows
                if r["bin"] == name
                and r["scores"]["transfer"]["joint"] == y
                and r["scores"]["continued"]["joint"] == z
            ]
            bins.append(
                {
                    "coverage": name,
                    "joint": label,
                    "n": len(sub),
                    **{k: sum(r["info"][k] for r in sub) for k in rows[0]["info"]},
                    "changed": sum(r["info"]["transfer"] > 0 for r in sub),
                    "distinct": sum(r["info"]["different"] > 0 for r in sub),
                    "rule": sum(r["scores"]["transfer"]["full_rule"] for r in sub),
                    "verified": sum(r["scores"]["transfer"]["verified"] for r in sub),
                    "lookup": sum(r["scores"]["lookup"]["joint"] for r in sub),
                }
            )
    return {
        "parallel_scores.csv": totals,
        "parallel_pairs.csv": pairs,
        "parallel_coverage.csv": bins,
    }


def run(root, val, adr, refs, full, published):
    hashes, get, _, cases, texts, truth = src.load_sources(val, adr, refs)
    tag = {
        "spec": digest(pred.SPEC),
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "refs": digest(refs),
        "draw": hashes,
        "modules": [digest(Path(m.__file__)) for m in (store, pred, rc)],
        "helpers": signature(
            (
                "grade_stitch_addresses",
                "paired8_transfer",
                "score_rule_recovery",
                "cluster_plan_rules",
                "rematch_coupled_images",
            )
        ),
    }

    def process(i, items, sig):
        proposal, plan, cont, hist = items
        draw, grade, hashes = get(i)
        ref = truth[i - 1]
        if not (
            proposal["draw"] == plan["input"][0] == hashes["draw8"]
            and hist["matched"] == hashes
            and cont["input"][0] == sig["protection_transfer"]
            and cont["input"][2] == hashes["grade8"]
            and all(
                cases[i - 1][k] == ref[k] for k in ("design_id", "garment_id", "images")
            )
        ):
            raise ValueError("Unpaired design")
        result = compare(
            {k: v[i - 1] for k, v in texts.items()},
            draw,
            grade,
            proposal["result"],
            plan["plan"],
            cont["result"],
            ref,
        )
        return {"group": hist["group"], **result}

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
