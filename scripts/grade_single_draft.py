"""Check blinded single-draft projection under the original Separate evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_redraw import (
    BASE,
    DRAW,
    FAIL,
    METRICS,
    assess,
    blank,
    cohort,
    project_metrics,
    reference,
    structure,
)
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_prefix_beam import compare
from seam_fragments import signature
from single_draft_projection import ARMS, GUIDED, PLAN
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

SOURCES = {
    "single_draft_projection": "single_draft_projection",
    "draw": "draw_conditional_links",
    "typed_construction_grade": "grade_typed_construction",
    "topology": "grade_conditional_links",
    "local_draft_grade": "grade_local_draft_guidance",
}
REGIONS = {"all": 500, "unseen": 111, "novel": 42}
PAIRS = (
    ("program", "joint"),
    ("geometry", "joint"),
    ("shift", "joint"),
    ("program", "geometry"),
    ("program", "shift"),
)
COMPARE = (
    "incidence",
    "exact",
    "complete",
    "t2",
    "verified",
    "joint",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def grade(i, items, sig, ref):
    a, b, g, t, r = items
    if not (
        a["design"] == ref["design_id"]
        and a["input"]["draw"] == g["input"]["draw"] == sig["draw"]
        and a["input"]["plans"] == b["input"] == t["input"][0] == r["input"]["plans"]
        and g["input"]["topology"] == r["input"]["topology"] == sig["topology"]
        and r["input"]["local_draft_guidance"] == a["input"]["local_draft_guidance"]
    ):
        raise ValueError("Different input")
    target = structure(json.loads(ref["geometry_text"]))
    truth = reference(ref)
    scores = {}
    proof = {}
    top = {}
    seq = {k: v.get("actions") for k, v in a["plans"].items()}
    for k in ARMS:
        owner = a["owners"][k]
        q = compare(shape(seq[k]) if seq[k] else None, target)
        top[k] = q
        if k in ("joint", "program") and any(
            r["scores"][k][key] != val for key, val in q.items()
        ):
            raise ValueError("Structural score drift")
        if k == "joint":
            res = project_metrics(g["scores"]["separate"], q)
            if i in PILOT:
                entry = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
                check = assess(entry, ref, truth, target, q)
                if check["scores"] != res or compact(g["proof"]["separate"]) != compact(
                    check["proof"]
                ):
                    raise ValueError("Changed pilot")
            scores[k] = res
            proof[k] = {"owner": "separate"}
        elif owner is None:
            if seq[k]:
                raise ValueError("Missing drawing")
            scores[k] = blank("rejected")["scores"]
            proof[k] = None
        elif owner != k:
            if seq[k] != seq[owner]:
                raise ValueError("Wrong owner")
            scores[k] = scores[owner].copy()
            proof[k] = {"owner": owner}
        else:
            alt = assess(a["entries"][k], ref, truth, target, q)
            scores[k] = alt["scores"]
            proof[k] = alt["proof"]
        scores[k].update({m: q[m] for m in ("incidence", "oriented", "exact")})
        scores[k]["changed"] = int(seq[k] != seq["joint"])
    return {
        "scores": scores,
        "proof": proof,
        "tags": r["tags"],
        "group": r["group"],
        "topology": top,
    }


def gate(a, b, s, n):
    tests = {
        "wins": int(a["verified"] > max(b["verified"], s["verified"])),
        "joint": int(a["joint"] >= b["joint"]),
        "failure": int(sum(a[k] for k in FAIL) <= sum(b[k] for k in FAIL)),
        "fidelity": int(min(a[k] - b[k] for k in ("iou_ppm", "f1_ppm")) >= -2000 * n),
    }
    return {**tests, "advance": int(all(tests.values()))}


def transitions(rows):
    out = []
    for k in ARMS[1:]:
        for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)):
            g = [
                (r["scores"]["joint"], r["scores"][k])
                for r in rows
                if r["scores"]["joint"]["incidence"] == x
                and r["scores"][k]["incidence"] == y
            ]
            d = {
                "method": k,
                "before": x,
                "after": y,
                "n": len(g),
                "changed": sum(b["changed"] for a, b in g),
            }
            for m in ("complete", "verified", "joint"):
                d[m + "_gain"] = sum(b[m] > a[m] for a, b in g)
                d[m + "_loss"] = sum(b[m] < a[m] for a, b in g)
            out.append(d)
    return out


def paired(rows):
    keys = [(*p, m) for p in PAIRS for m in COMPARE]
    d = np.array(
        [[r["scores"][a][m] - r["scores"][b][m] for a, b, m in keys] for r in rows],
        float,
    )
    d /= np.array([1e6 if m.endswith("_ppm") else 1 for a, b, m in keys])
    groups = cluster([r["group"] for r in rows], d)
    result = []
    for (a, b, m), x, (avg, lo, hi), c in zip(
        keys, d.T, interval(d), groups, strict=True
    ):
        if c["groups"] != 325 or c["delta_ppm"] != avg:
            raise ValueError("Group drift")
        result.append(
            {
                "left": a,
                "right": b,
                "metric": m,
                "gain": int(sum(x > 0)),
                "loss": int(sum(x < 0)),
                "ppm": int(avg),
                "lo": int(lo),
                "hi": int(hi),
                "group_lo": c["lo_ppm"],
                "group_hi": c["hi_ppm"],
            }
        )
    return result


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Cohort drift")
    totals = []
    for tag, n in REGIONS.items():
        data = [r["scores"] for r in rows if tag in r["tags"]]
        if len(data) != n:
            raise ValueError("Wrong stratum")
        z = {
            k: {
                v: sum(r[k][v] for r in data)
                for v in (*METRICS, *FAIL, "incidence", "oriented", "exact", "changed")
            }
            for k in ARMS
        }
        if tag == "all":
            decision = gate(z["program"], z["joint"], z["shift"], n)
        for k, score in z.items():
            if (
                sum(
                    score[m]
                    for m in (*FAIL, "valid", "relation_rejected", "solver_failed")
                )
                != n
            ):
                raise ValueError("Missing status")
            for m in ("iou_ppm", "f1_ppm"):
                score[m] = round(score[m] / n)
            totals.append({"support": tag, "method": k, "n": n, **score})
    if [
        totals[0][k] for k in ("complete", "verified", "joint", "iou_ppm", "f1_ppm")
    ] != [184, 115, 60, 740994, 769419]:
        raise ValueError("Baseline drift")
    return {
        "single_draft_scores.csv": totals,
        "single_draft_gate.csv": [decision],
        "single_draft_pairs.csv": paired(rows),
        "single_draft_changes.csv": transitions(rows),
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    a = src["single_draft_projection"][0]
    if not (
        a["plan"] == digest(PLAN)
        and a["sources"]["draw"] == h["draw"] == DRAW
        and a["sources"]["local_draft_guidance"] == GUIDED
        and a["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and h["typed_construction_grade"] == BASE
        and h["local_draft_grade"]
        == "9b532c95c6d2848eedae38059bab5b91c13f6b0e29235ad5e07377cbaf0f2457"
    ):
        raise ValueError("Wrong protocol")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": a["plan"],
        "helpers": {
            **src["typed_construction_grade"][0]["helpers"],
            **src["local_draft_grade"][0]["helpers"],
            **signature(
                (*SOURCES.values(), "grade_cone", "grade_neutral_joint", "grade_redraw")
            ),
        },
    }
    out = root / "single_draft_grade"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed totals")
        print("Verified single-draft projections")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        data = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append({"rank": i, "input": sig, **grade(i, data, sig, truth[i - 1])})
        if i % 50 == 0 or first:
            print("graded", i, flush=True)
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
