"""Grade panel and graph recovery, preserving original model mistakes as strata."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_presence_mass import ARMS, PLANS
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from seam_multiplicity import adjacency, classify
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

SOURCES = {
    "presence_mass": "plan_presence_mass",
    "plans": "plan_conditional_links",
    "seam_multiplicity": "seam_multiplicity",
    "topology": "grade_conditional_links",
}
REGIONS = {
    "all": 500,
    "panels": 91,
    "neighbors": 69,
    "parallel": 16,
    "both": 8,
    "correct": 316,
    "unseen": 111,
    "novel": 42,
}
METRICS = (
    "panels",
    "stitches",
    "both",
    "incidence",
    "oriented",
    "exact",
    "local_correct",
    "selected_correct",
)


def names(a, base, target, prefix):
    s, b = set(a), set(base)
    return {
        prefix + "_missing": len(target - s),
        prefix + "_extra": len(s - target),
        prefix + "_correct": int(s == target),
        prefix + "_add": len(s - b),
        prefix + "_drop": len(b - s),
    }


def evaluate(pred, old, m, t, target):
    a = pred["pred"]
    first = a["joint"]
    if first["plan"] != old["plans"]["joint"]:
        raise ValueError("Original plan changed")
    scores = {}
    for k, v in a.items():
        tokens = v["plan"].get("actions")
        obj = shape(tokens) if tokens else None
        if obj is not None and len(obj[0]) != len(v["selected"]):
            raise ValueError("Lost slot")
        z = compare(obj, target)
        if k == "joint" and any(t["results"]["joint"][f] != u for f, u in z.items()):
            raise ValueError("Original score drift")
        for tag in ("local", "selected"):
            z.update(names(v[tag], first[tag], set(target[0]), tag))
        if z["local_drop"]:
            raise ValueError("Lost active choice")
        if obj is None:
            z["selected_correct"] = 0
        panel, stitch = [
            len(x) - len(y) for x, y in zip(target, obj or ({}, []), strict=True)
        ]
        reason = classify(adjacency(obj), adjacency(target)) if obj else "rejected"
        if k == "joint" and reason != m["menu"]["reason"]:
            raise ValueError("Changed structural reason")
        z.update(
            panel_deficit=max(0, panel),
            panel_surplus=max(0, -panel),
            stitch_deficit=max(0, stitch),
            stitch_surplus=max(0, -stitch),
            changed=int(tokens != first["plan"]["actions"]),
            reason=reason,
        )
        scores[k] = z
    tags = ["all", m["menu"]["reason"]] + [k for k in ("novel", "unseen") if m[k]]
    return {"scores": scores, "tags": tags, "group": contour_key(*target)}


def decision(scores, pairs):
    z = {(r["support"], r["method"]): r for r in scores}
    p = next(v for v in pairs if v["method"] == "both" and v["metric"] == "incidence")
    a = z["all", "both"]
    flags = {
        "intervals": int(min(p["lo"], p["group_lo"]) > 0),
        "shift": int(a["incidence"] > z["all", "shift"]["incidence"]),
        "contour": int(a["exact"] >= z["all", "joint"]["exact"]),
        "novel": int(
            z["novel", "both"]["incidence"] >= z["novel", "joint"]["incidence"]
        ),
    }
    return {**flags, "redraw": int(all(flags.values()))}


def tables(rows):
    totals = []
    for tag, n in REGIONS.items():
        g = [r["scores"] for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Missing original stratum")
        for k in ARMS:
            data = [r[k] for r in g]
            totals.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    **{m: sum(v[m] for v in data) for m in data[0] if m != "reason"},
                    **{
                        "fail_" + m: sum(v["reason"] == m for v in data)
                        for m in (
                            "rejected",
                            "panels",
                            "neighbors",
                            "parallel",
                            "loops",
                            "either",
                            "both",
                        )
                    },
                }
            )
    keys = [(k, m) for k in ARMS[1:] for m in METRICS]
    d = np.array(
        [[r["scores"][k][m] - r["scores"]["joint"][m] for k, m in keys] for r in rows],
        float,
    )
    groups = cluster([r["group"] for r in rows], d)
    pairs = []
    for (k, m), x, (avg, lo, hi), c in zip(keys, d.T, interval(d), groups, strict=True):
        if c["groups"] != 325 or c["delta_ppm"] != avg:
            raise ValueError("Changed weights")
        pairs.append(
            {
                "method": k,
                "metric": m,
                "gain": int(sum(x > 0)),
                "loss": int(sum(x < 0)),
                "ppm": int(avg),
                "lo": int(lo),
                "hi": int(hi),
                "groups": c["groups"],
                "group_lo": c["lo_ppm"],
                "group_hi": c["hi_ppm"],
            }
        )
    return {
        "presence_scores.csv": totals,
        "presence_pairs.csv": pairs,
        "presence_decision.csv": [decision(totals, pairs)],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    a = src["presence_mass"][0]
    if not (
        a["plan"] == digest(Path("docs/presence-mass.md"))
        and a["plans"] == h["plans"] == PLANS
        and a["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and h["seam_multiplicity"]
        == "aa8cf1c6ad1db89d10cd4d5e0d110459d3ffa97a3969142f22136bd9ca556f65"
    ):
        raise ValueError("Wrong protocol")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": a["plan"],
        "helpers": {
            **src["seam_multiplicity"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "cluster_plan_rules",
                    "score_anonymous_beam",
                    "score_prefix_beam",
                    "summarize_visual_mates",
                )
            ),
        },
    }
    out = root / "presence_grade"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed totals")
        print("Verified presence experiment")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        pred, old, m, t = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            pred["input"] == t["input"][0] == m["input"]["plans"] == sig["plans"]
            and m["input"]["topology"] == sig["topology"]
        ):
            raise ValueError("Wrong image")
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        rows.append({"rank": i, "input": sig, **evaluate(pred, old, m, t, target)})
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["presence_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
