"""Independently rematch solved drawings and bound numerical candidate coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_program_peers import LOOK, grade, study
from paired_controls import references
from paired_program_peers import archive, operations
from predict_stitch_program import digest
from program_peer_tables import FIELDS
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from visual_gather_votes import ARMS, PLAN, substitute

PRED = "83c224922d543109d9bcd0c6f6be75ce1fd864da4415382a198c7a1977e0981c"
PRIOR = "631c89603602439ef00ff56c2747f92f20c82b34bd90274186854ec0c16561d4"
METHODS = ("emitted", *ARMS)
MORE = (
    "changed",
    "other",
    "other_match",
    "other_side",
    "gather",
    "other_gain",
    "other_loss",
)
TEST = ("other", "correct", "full_rule", "verified", "t2", "joint", "iou_ppm", "f1_ppm")


def trace(item, text, old, target, p, out):
    scores = {
        m: {**out["scores"][p["owners"].get(m, m)], **dict.fromkeys(MORE, 0)}
        for m in METHODS
    }
    if "invalid" in item:
        if p["plan"] or p["solutions"]:
            raise ValueError("Prediction on rejected input")
        return scores, 0, 0
    links = old["proof"]["program"]["initial"]
    labels = expected(*target)
    raw = operations(item, "emitted")
    predictions = {}
    for m, r in scores.items():
        ops = raw if m == "emitted" else substitute(raw, p["plan"], m)
        owner = p["owners"].get(m, m)
        actual = raw if owner == "emitted" else p["solutions"][owner]["operations"]
        if actual != ops:
            raise ValueError("Wrong numerical program")
        r["changed"] = sum(a != b for a, b in zip(raw, ops, strict=True))
        predictions[m] = {pair(*x[1:3]): x for x in ops}
    hits = dict.fromkeys(METHODS, 0)
    available = 0
    for s, link in zip(json.loads(text)["stitches"], links, strict=True):
        if link["source"] == "unmatched":
            continue
        if link["source"] != "gt_match":
            raise ValueError("Expected independent match")
        a, b = s[:2]
        u, v = link["gt"]
        kind, donor, t, length = labels[pair(u, v)]
        right = tuple(a if tuple(u) == donor else b)
        event = {}
        for m, r in scores.items():
            op = predictions[m][pair(a, b)]
            acc = agreement(kind, t, length, op, right)
            ok = acc.get("three", 0)
            event[m] = ok
            hits[m] += ok
            if kind == "gather":
                r["gather"] += ok
                if abs(t - 1.1) > 1e-6:
                    r["other"] += ok
                    r["other_match"] += 1
                    r["other_side"] += acc.get("side", 0)
                    r["other_gain"] += int(ok > event["emitted"])
                    r["other_loss"] += int(ok < event["emitted"])
        available += max(event.values())
    for m, r in scores.items():
        if not r["solver_failed"] and (
            hits[m] != r["correct"]
            or r["full_rule"] != int(r["complete"] and hits[m] == len(labels))
        ):
            raise ValueError("Instruction score drift")
    return (
        scores,
        int(scores["emitted"]["complete"] and available == len(labels)),
        available,
    )


def gate(rows):
    def total(m, k, subset=None):
        return sum(r["scores"][m][k] for r in rows if not subset or r[subset])

    z = {}
    for k in ("other", "joint"):
        z[k + "_lead"] = total("image", k) - max(
            total(m, k) for m in METHODS if m != "image"
        )
    z["nonmodal_joint"] = total("image", "joint", "nonmodal") - total(
        "emitted", "joint", "nonmodal"
    )
    for k in ("verified", "iou_ppm", "f1_ppm"):
        z[k + "_diff"] = total("image", k) - total("emitted", k)
    z["advance"] = int(
        min(z["other_lead"], z["joint_lead"], z["nonmodal_joint"]) > 0
        and z["verified_diff"] >= 0
        and min(z["iou_ppm_diff"], z["f1_ppm_diff"]) >= -5000 * len(rows)
    )
    z["additional_sets"] = sum(
        r["available"] - r["scores"]["emitted"]["full_rule"]
        for r in rows
        if r["nonmodal"]
    )
    z["redirect"] = int(z["additional_sets"] < 5)
    return z


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong cohort")
    totals = []
    bounds = []
    for tag, n in (
        ("all", 500),
        ("nonmodal", 303),
        ("complete_other", 37),
        ("novel", 42),
    ):
        group = [r for r in rows if tag == "all" or r[tag]]
        if len(group) != n:
            raise ValueError("Wrong stratum")
        for m in METHODS:
            sums = {k: sum(r["scores"][m][k] for r in group) for k in (*FIELDS, *MORE)}
            for k in ("f1_ppm", "iou_ppm"):
                sums[k] = round(sums[k] / n)
            totals.append({"support": tag, "method": m, "n": n, **sums})
        counts = {
            k: sum(max(s[k] for s in r["scores"].values()) for r in group)
            for k in ("full_rule", "verified", "joint")
        }
        counts.update(
            {
                k: sum(r[k] for r in group)
                for k in ("available", "seams", "predicted", "exact", "named", "solves")
            }
        )
        bounds.append({"support": tag, "n": n, **counts})
    base = totals[0]
    if [
        base[k]
        for k in (
            "other_match",
            "correct",
            "full_rule",
            "verified",
            "joint",
            "generation_rejected",
        )
    ] != [675, 6557, 67, 76, 64, 32]:
        raise ValueError("Original baseline")
    keys = [(m, k) for m in METHODS if m != "image" for k in TEST]
    delta = np.array(
        [
            [
                (r["scores"]["image"][k] - r["scores"][m][k])
                / (1e6 if k.endswith("_ppm") else 1)
                for m, k in keys
            ]
            for r in rows
        ]
    )
    paired = cluster([r["group"] for r in rows], delta)
    contrasts = []
    for (m, k), v, summary in zip(keys, delta.T, paired, strict=True):
        if summary["groups"] != 325:
            raise ValueError("Changed clusters")
        contrasts.append(
            {
                "control": m,
                "metric": k,
                "higher": int(sum(v > 0)),
                "lower": int(sum(v < 0)),
                **summary,
            }
        )
    return {
        "visual_gather_scores.csv": totals,
        "visual_gather_bounds.csv": bounds,
        "visual_gather_pairs.csv": contrasts,
        "visual_gather_gate.csv": [gate(rows)],
    }


def run(val, refs, draw, lookup, root, first, published):
    cases, texts, df, lf = study(val, refs, draw, lookup)
    src = root / "visual_gather"
    prior = root / "chord_assessment"
    if (
        digest(src / "all/done.json") != PRED
        or digest(prior / "all/done.json") != PRIOR
    ):
        raise ValueError("Wrong input archive")
    meta, pf = inputs(src, "all", "visual_gather_votes")
    oldmeta, af = inputs(prior, "all", "grade_chord_reach")
    if meta["plan"] != digest(PLAN) or oldmeta["refs"] != digest(refs):
        raise ValueError("Wrong protocol")
    out = root / "visual_gather_grade"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": meta["plan"],
        "prediction": PRED,
        "original": PRIOR,
        "lookup": LOOK,
        "refs": digest(refs),
        "helpers": {
            **meta["helpers"],
            **oldmeta["helpers"],
            **signature(
                (
                    "visual_gather_votes",
                    "grade_program_peers",
                    "grade_stitch_addresses",
                    "score_rule_recovery",
                    "program_peer_tables",
                    "grade_chord_reach",
                )
            ),
        },
    }

    def sig(name):
        return [f[name] for f in (df, lf, pf, af)]

    if published:
        recorded, ff = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, ff, i) for i in range(1, 501)]
        if recorded != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Changed audit")
        for k, data in tables(rows).items():
            if (
                render(data) != (out / "all" / k).read_bytes()
                or render(data) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Published score drift")
        print("Verified visual multiplier scores, contrasts and bounds")
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        d = checked(draw, df, i)
        old = checked(lookup, lf, i)
        p = checked(src, pf, i)
        a = checked(prior, af, i)
        case = cases[i - 1]
        if not (
            case["design_id"] == d["design"]
            and p["input"] == old["input"] == df[name]
            and a["input"][1:3] == [df[name], lf[name]]
        ):
            raise ValueError("Changed input")
        target = reference(targets[case["garment_id"]])
        item = d["drawings"]["program"]
        result = grade(i, texts[i - 1], item, old, p, target)
        scores, available, seams = trace(item, texts[i - 1], old, target, p, result)
        if any(
            scores["emitted"][k] != a["scores"]["E"]["base"][k]
            for k in (*FIELDS, "other")
        ):
            raise ValueError("Changed control")
        return {
            "input": sig(name),
            "group": a["group"],
            "nonmodal": a["nonmodal"],
            "complete_other": a["nonmodal"] * scores["emitted"]["complete"],
            "novel": a["novel"],
            "scores": scores,
            "available": available,
            "seams": seams,
            "predicted": len(p["plan"]),
            "solves": len(p["solutions"]),
            **{
                k: sum(y["level"] == k for y in p["plan"].values())
                for k in ("exact", "named")
            },
            "post": result["proofs"],
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
