"""Replay unchanged grades and independently check corrected geometry."""

import argparse
from pathlib import Path

import numpy as np
from audit_request_transfer import solution
from check_contour_overlap import GRADE
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_contour_amounts import LOCK
from grade_generated_ease import grade
from paired_controls import references
from paired_program_peers import archive
from predict_stitch_program import digest
from program_peer_tables import FIELDS
from reserve_receiver_error import MODES, POLICIES, SPEC
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from summarize_visual_mates import interval
from trace_paired_policy_disagreement import study

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

PRED = "5f8ab4525a274d4833c46c80267ead889b121cf4ba2bb022e97f40ab888861dd"
FLAGS = ("t2", "verified", "joint", "t1_fail")
LINKS = (("reserve", "tight"), ("reserve", "original"), ("tight", "original"))
STATUS = ("rejected", "ineligible", "inside", "stationary", "guard", "changed")


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing inputs")
    scores = []
    pairs = []
    status = []
    for k in POLICIES:
        for m in ("original", *MODES):
            vs = [r["scores"][k][m] for r in rows]
            scores.append(
                dict(
                    policy=k,
                    mode=m,
                    n=len(vs),
                    **{f: sum(v[f] for v in vs) for f in FIELDS},
                )
            )
            if m != "original":
                reasons = [r["notes"].get(k + "_" + m, "rejected") for r in rows]
                if not set(reasons) <= set(STATUS):
                    raise ValueError("Unknown decision")
                status.append(
                    dict(policy=k, mode=m, **{s: reasons.count(s) for s in STATUS})
                )
        for a, b in LINKS:
            z = np.array(
                [
                    [r["scores"][k][a][f] - r["scores"][k][b][f] for f in FLAGS]
                    for r in rows
                ]
            )
            for f, col, (avg, lo, hi) in zip(FLAGS, z.T, interval(z), strict=True):
                pairs.append(
                    {
                        "policy": k,
                        "method": a,
                        "control": b,
                        "metric": f,
                        "gain": int(sum(col > 0)),
                        "loss": int(sum(col < 0)),
                        "ppm": avg,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return {
        "reserve_scores.csv": scores,
        "reserve_effects.csv": pairs,
        "reserve_status.csv": status,
    }


def promote(scores):
    z = {r["mode"]: r for r in scores if r["policy"] == "emitted_contour"}
    a, b, c = (z[k] for k in ("reserve", "tight", "original"))
    return (
        a["joint"] >= b["joint"] + 2
        and a["joint"] > c["joint"]
        and a["t1_fail"] <= c["t1_fail"]
        and all(a[f] >= c[f] - 500000 for f in ("iou_ppm", "f1_ppm"))
    )


def run(val, refs, draw, lookup, root, first, published):
    cases, texts, df, lf = study(val, refs, draw, lookup)
    src = [
        (root / "plans", "project_contour_amounts", LOCK),
        (root / "grade", "grade_contour_amounts", GRADE),
        (root / "reserve", "reserve_receiver_error", PRED),
    ]
    indexes = [inputs(p, "all", s) for p, s, h in src]
    if any(digest(p / "all/done.json") != h for p, s, h in src) or indexes[-1][0][
        "plan"
    ] != digest(SPEC):
        raise ValueError("Wrong inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": [h for p, s, h in src],
        "refs": digest(refs),
        "plan": digest(SPEC),
        "helpers": {
            **indexes[-1][0]["helpers"],
            **signature(
                (
                    "reserve_receiver_error",
                    "grade_generated_ease",
                    "grade_contour_amounts",
                    "program_peer_tables",
                    "paired_controls",
                    "trace_paired_policy_disagreement",
                    "audit_request_transfer",
                    "summarize_visual_mates",
                    "rematch_coupled_images",
                )
            ),
        },
    }
    out = root / "reserve_grade"
    if published:
        meta, f = inputs(out, "all", Path(__file__).stem)
        tab = tables([checked(out, f, i) for i in range(1, 501)])
        if meta != stamp or any(
            render(rows) != p.read_bytes()
            for k, rows in tab.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different tables")
        print("Verified receiver reserve, promote", promote(tab["reserve_scores.csv"]))
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        sig = [f[name] for a, f in indexes]
        plans, prior, proposals = [
            checked(p, f, i) for (p, s, h), (_, f) in zip(src, indexes, strict=True)
        ]
        d = checked(draw, df, i)
        case = cases[i - 1]
        if not (
            d["design"] == case["design_id"]
            and proposals["input"] == [df[name], sig[0]]
            and prior["input"] == [df[name], lf[name], sig[0]]
            and bool(proposals["rejected"])
            == bool(prior["scores"]["emitted"]["generation_rejected"])
        ):
            raise ValueError("Different rank")
        scores = {}
        proof = {}
        updates = proposals.get("solutions", {})
        redo = not proposals["rejected"] and (i <= 8 or bool(updates))
        if redo:
            p = parse_output(texts[i - 1], "program")[0]
            target = reference(targets[case["garment_id"]])
            mapping, info = intent_transfer(p, *target)
            links = info["per_stitch"]
            if (
                links != checked(lookup, lf, i)["proof"]["program"]["initial"]
                or info["n_declared"]
            ):
                raise ValueError("Changed independent assignment")
        seen = {}
        for k in POLICIES:
            old = prior["scores"][k]
            scores[k] = {"original": old}
            if redo:
                s = solution(d["drawings"]["program"], plans, k)
                if i <= 8:
                    chk, _ = grade(p, mapping, links, target, s, old, s)
                    if any(chk[f] != old[f] for f in FIELDS):
                        raise ValueError("Pilot baseline drift")
            for m in MODES:
                name = k + "_" + m
                owner = proposals.get("owners", {}).get(name)
                if not owner:
                    scores[k][m] = old
                    continue
                u = updates[owner]
                if (
                    not old["own"]
                    or u["after"] >= u["before"]
                    or u["operations"] != s["operations"]
                ):
                    raise ValueError("Invalid intervention")
                token = compact([u["operations"], u["vertices"]])
                if token not in seen:
                    after, record = grade(p, mapping, links, target, s, old, u)
                    if not after["own"]:
                        raise ValueError("Lost compliance")
                    seen[token] = (name, {f: after[f] for f in FIELDS})
                    proof[name] = record
                else:
                    proof[name] = {"owner": seen[token][0]}
                scores[k][m] = seen[token][1]
                if any(
                    scores[k][m][f] != old[f]
                    for f in (
                        "complete",
                        "matched",
                        "correct",
                        "kind",
                        "side",
                        "full_rule",
                    )
                ):
                    raise ValueError("Changed request")
        return {
            "input": sig,
            "scores": scores,
            "proof": proof,
            "notes": proposals.get("notes", {}),
        }

    rows = archive(out, stamp, first, evaluate, tables)
    part = "first" if first else "all"
    for p in sorted((out / part).glob("*.csv")):
        print(p.name, digest(p))
    if not first:
        print("promote", promote(tables(rows)["reserve_scores.csv"]))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
