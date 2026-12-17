"""Compare two sealed image-only plans at equal classifier capacity."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from decode_quadrant_plans import MIXED
from draw_port_stream import checked
from grade_quadrant_plans import METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_port_balance import PLAN

SOURCES = {
    "port_balance_plans": "decode_port_balance",
    "plans": "plan_conditional_links",
    "quadrant_grade": "grade_quadrant_plans",
    "topology": "grade_conditional_links",
}
PRIOR = "5d25df1376d02d8bb8469170c654f0ede2cb394f3dd1f617c4f7c0aea483c61b"
METHODS = ("joint", "balance")


def assess(items, sig, ref):
    pred, original, prev, top = items
    target = structure(json.loads(ref["geometry_text"]))
    group = hashlib.sha256(repr(contour_key(*target)).encode()).hexdigest()
    if not (
        group == prev["group"]
        and pred["input"] == top["input"][0] == sig["plans"]
        and prev["input"][1] == sig["topology"]
        and pred["plans"]["joint"] == original["plans"]["joint"]
    ):
        raise ValueError("Rows misaligned")
    scores = {}
    for k in METHODS:
        p = pred["plans"][k]
        a = compare(shape(p["actions"]) if "actions" in p else None, target)
        scores[k] = {m: a[m] for m in METRICS}
    if scores["joint"] != prev["scores"]["mixed"]:
        raise ValueError("Control drift")
    return {"tags": prev["tags"], "group": group, "scores": scores}


def gate(scores):
    def delta(t, m):
        return scores[t, "balance"][m] - scores[t, "joint"][m]

    gains = delta("all", "incidence")
    novel = delta("novel", "incidence")
    outside = scores["outside", "balance"]["incidence"]
    return {
        "draw": int(
            gains > 0
            and novel >= 0
            and min(delta("all", m) for m in ("oriented", "exact")) >= 0
        ),
        "coverage": int(novel >= 3 and outside >= 2),
        "graph_delta": gains,
        "novel_delta": novel,
        "outside": outside,
    }


def tables(rows):
    scores = {}
    pairs = []
    for tag, n in SUPPORT.items():
        part = [r for r in rows if tag in r["tags"]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        for k in METHODS:
            scores[tag, k] = {
                "support": tag,
                "method": k,
                "n": n,
                **{m: sum(r["scores"][k][m] for r in part) for m in METRICS},
            }
        x = np.array(
            [
                [r["scores"]["balance"][m] - r["scores"]["joint"][m] for m in METRICS]
                for r in part
            ]
        )
        if tag not in ("all", "novel", "unseen", "outside"):
            continue
        groups = cluster([r["group"] for r in part], x)
        for m, t, (avg, lo, hi), g in zip(
            METRICS, x.T, interval(x), groups, strict=True
        ):
            if avg != g["delta_ppm"] or (tag == "all" and g["groups"] != 325):
                raise ValueError("Wrong clusters")
            pairs.append(
                {
                    "support": tag,
                    "metric": m,
                    "gain": int(sum(t > 0)),
                    "loss": int(sum(t < 0)),
                    "delta_ppm": avg,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                    "groups": g["groups"],
                    "graph_lo": g["lo_ppm"],
                    "graph_hi": g["hi_ppm"],
                }
            )
    return {
        "balance_plans.csv": list(scores.values()),
        "balance_contrasts.csv": pairs,
        "balance_decision.csv": [gate(scores)],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    p = src["port_balance_plans"][0]
    if not (
        hashes["plans"] == MIXED == p["baseline"]
        and hashes["quadrant_grade"] == PRIOR
        and p["plan"] == digest(PLAN)
        and p["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and p["fit"] == digest(root / "port_balance_fit/all/done.json")
    ):
        raise ValueError("Changed comparison")
    out = root / "port_balance_grade"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **src["quadrant_grade"][0]["helpers"],
            **p["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "score_prefix_beam",
                    "score_anonymous_beam",
                    "stitch_topology",
                )
            ),
        },
        "plan": p["plan"],
        "sources": hashes,
    }
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, f, i) for i in range(1, 501)])
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed report")
        print("Verified comparison")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        h = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append({"rank": i, "input": h, **assess(items, h, truth[i - 1])})
    t = {} if first else tables(rows)
    seal(out, meta, rows, first, t)
    for v in t.values():
        print(render(v[:8]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
