"""Evaluate the four frozen role-by-reader crossings and count pairwise conflicts."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_program_peers import CONTROLS, grade
from paired_controls import references
from paired_program_peers import DRAW, archive
from predict_stitch_program import digest
from program_peer_tables import FIELDS, conflict
from project_contour_amounts import ARMS, FIT, PROTOCOL
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval
from trace_paired_policy_disagreement import LOOK, study

LOCK = "0ebe4f1cbf2913fbc0db03e9c47689e3a41895937d1d12f85255250b58af2e9e"
METHODS = (*CONTROLS, *ARMS)
PAIRS = (
    ("emitted_contour", "emitted_frequency"),
    ("emitted_contour", "emitted"),
    ("emitted_frequency", "emitted"),
    ("procedure_contour", "procedure_frequency"),
    ("procedure_contour", "procedure"),
    ("procedure_frequency", "procedure"),
    ("emitted_contour", "procedure_contour"),
    ("emitted_frequency", "procedure_frequency"),
    ("emitted", "procedure"),
)
ENDPOINTS = ("full_rule", "verified", "joint", "t2", "own", "t1_fail")


def summarize_pairs(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["requests"]:
            groups[r["key"]].append(r)
    pairs = []
    for g in groups.values():
        for a, b in combinations(g, 2):
            if a["requests"].keys() != b["requests"].keys():
                raise ValueError("Misaligned address")
            if any(conflict(u, b["requests"][k]) for k, u in a["requests"].items()):
                pairs.append((a, b))
    selected = [
        p
        for p in pairs
        if all(r["scores"]["emitted"]["side"] == len(r["requests"]) for r in p)
    ]
    result = []
    for name, pool in [("all", pairs), ("roles", selected)]:
        for m in METHODS:
            winners = [p for p in pool if all(r["scores"][m]["full_rule"] for r in p)]
            result.append(
                {
                    "subset": name,
                    "method": m,
                    "pairs": len(pool),
                    "designs": len({r["rank"] for p in pool for r in p}),
                    "both": len(winners),
                    "covered": len({r["rank"] for p in winners for r in p}),
                    "both_verified": sum(
                        all(r["scores"][m]["verified"] for r in p) for p in pool
                    ),
                    "both_joint": sum(
                        all(r["scores"][m]["joint"] for r in p) for p in pool
                    ),
                }
            )
    return result


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing cases")
    totals = []
    pairs = []
    for k in METHODS:
        table = [r["scores"][k] for r in rows]
        totals.append(
            dict(method=k, n=len(rows), **{m: sum(x[m] for x in table) for m in FIELDS})
        )
    for a, b in PAIRS:
        z = np.array(
            [[r["scores"][a][k] - r["scores"][b][k] for k in ENDPOINTS] for r in rows]
        )
        for k, col, (avg, lo, hi) in zip(ENDPOINTS, z.T, interval(z), strict=True):
            pairs.append(
                {
                    "method": a,
                    "control": b,
                    "metric": k,
                    "gain": int(sum(col > 0)),
                    "loss": int(sum(col < 0)),
                    "ppm": avg,
                    "lo": lo,
                    "hi": hi,
                }
            )
    conflict_table = summarize_pairs(rows)
    if any(
        r["pairs"] != {"all": 185, "roles": 41}[r["subset"]] for r in conflict_table
    ):
        raise ValueError("Wrong conflict population")
    return {
        "carc_scores.csv": totals,
        "carc_pairs.csv": pairs,
        "carc_conflicts.csv": conflict_table,
    }


def normalize(p, z):
    if p["key"] is None:
        if p["owners"] or not z["scores"]["emitted"]["generation_rejected"]:
            raise ValueError("Different generation")
    elif set(p["owners"]) != set(ARMS):
        raise ValueError("Incomplete policies")
    scores = {k: z["scores"][k] for k in CONTROLS}
    for k in ARMS:
        base = k.split("_")[0]
        v = z["scores"][p["owners"].get(k, base)]
        if not v["solver_failed"] and any(
            v[m] != scores[base][m]
            for m in ("matched", "complete", "side", "kind", "generation_rejected")
        ):
            raise ValueError("Changed roles or initial matching")
        scores[k] = v
    return {**z, "scores": scores}


def run(validation, refs, draw, lookup, root, first, published):
    cases, texts, df, lf = study(validation, refs, draw, lookup)
    plans = root / "plans"
    src, idx = inputs(plans, "all", "project_contour_amounts")
    if not (
        digest(plans / "all/done.json") == LOCK
        and src["bank"] == FIT
        and src["plan"] == digest(PROTOCOL)
        and src["draw"] == DRAW
        and src["codec"] == digest(Path("sewable/gen/stitch_program.py"))
    ):
        raise ValueError("Changed blind drawing")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "prediction": LOCK,
        "lookup": LOOK,
        "refs": digest(refs),
        "plan": src["plan"],
        "helpers": {
            **src["helpers"],
            **signature(
                (
                    "grade_stitch_addresses",
                    "grade_program_peers",
                    "project_contour_amounts",
                    "summarize_visual_mates",
                    "paired_program_peers",
                    "program_peer_tables",
                    "paired_controls",
                    "score_rule_recovery",
                    "rematch_coupled_images",
                )
            ),
        },
    }
    out = root / "grade"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Wrong tables")
        print("Verified aggregate tables")
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        case = cases[i - 1]
        p = checked(plans, idx, i)
        d = checked(draw, df, i)
        old = checked(lookup, lf, i)
        if not (
            case["design_id"] == d["design"] and p["input"] == old["input"] == df[name]
        ):
            raise ValueError("Changed design")
        target = reference(targets[case["garment_id"]])
        z = grade(i, texts[i - 1], d["drawings"]["program"], old, p, target)
        return {"input": [df[name], lf[name], idx[name]], **normalize(p, z)}

    archive(out, stamp, first, evaluate, tables)
    part = "first" if first else "all"
    if not first:
        for p in sorted((out / part).glob("*.csv")):
            print(p.name, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
