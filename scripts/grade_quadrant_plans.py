"""Pair independent structural outcomes with the original Joint predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from decode_quadrant_plans import METHODS
from draw_port_stream import checked
from grade_typed_links import METRICS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

SOURCES = {
    "quadrant_plans": "decode_quadrant_plans",
    "topology": "grade_conditional_links",
    "repeated_coverage": "repeated_coverage",
    "second_grade": "grade_second_choice",
    "ordered_radius": "audit_neutral_order",
}
HASHES = [
    "d48e612a65756d9ea5ccea28f962f305b02c5ffc95af220a54b630095cb68637",
    "3357698e61356c03aefdb30825f5bb358ee4ca35e5443ba6a5b26bd51d4be146",
    "0daedd8d854a292bf905a4b714b1c3ef6fdac179fadde38eb46c849ab95fde07",
    "0712532e6103e183c599fc8c141b1eaba55ea57b8fdf82a0941eeec20bf5c119",
]
CONTRASTS = (("principal", "mixed"), ("principal", "local"), ("local", "mixed"))
SUPPORT = {
    "all": 500,
    "unseen": 111,
    "novel": 42,
    "outside": 31,
    "added": 12,
    "count_wrong": 175,
    "degree_wrong": 9,
    "geometric": 135,
    "complete": 181,
}


def evaluate(items, hashes, ref):
    pred, base, prior, old, obs = items
    if not (
        pred["input"] == base["input"][0]
        and prior["input"] == old["input"][1]
        and obs["input"]["topology"] == hashes[1]
        and prior["unseen"] == ("unseen" in base["tags"])
        and prior["novel"] == ("novel" in old["tags"])
    ):
        raise ValueError("Unpaired input")
    target = structure(json.loads(ref["geometry_text"]))
    group = hashlib.sha256(repr(contour_key(*target)).encode()).hexdigest()
    tags = list(old["tags"])
    if prior["novel"] and not prior["coverage"]["union"]["incidence"]:
        tags.append("outside")
    tags.append(
        {
            "panels": "count_wrong",
            "stitches": "count_wrong",
            "degrees": "degree_wrong",
            "complete": "complete",
        }.get(obs["reason"], "geometric")
    )
    scores = {}
    for k in METHODS:
        p = pred["plans"][k]
        s = compare(shape(p["actions"]) if "actions" in p else None, target)
        if k == "mixed" and any(s[m] != base["results"]["joint"][m] for m in METRICS):
            raise ValueError("Changed baseline")
        scores[k] = {m: s[m] for m in METRICS}
    return {
        "rank": pred["rank"],
        "input": hashes,
        "group": group,
        "tags": tags,
        "scores": scores,
    }


def gate(scores, pairs):
    def v(tag, k, m="incidence"):
        (r,) = [r for r in scores if r["support"] == tag and r["method"] == k]
        return r[m]

    (b,) = [
        r
        for r in pairs
        if (r["method"], r["control"], r["metric"])
        == ("principal", "mixed", "incidence")
    ]
    exact = v("all", "principal", "exact") - v("all", "mixed", "exact")
    novel = v("novel", "principal") - v("novel", "mixed")
    outside = v("outside", "principal")
    advance = (
        v("all", "principal") > max(v("all", k) for k in ("local", "mixed"))
        and min(b["lo_ppm"], b["graph_lo"]) > 0
        and exact >= 0
        and novel >= 0
    )
    return {
        "exact_change": exact,
        "novel_change": novel,
        "outside": outside,
        "draw": int(advance),
        "coverage": int(novel >= 3 and outside >= 2 and exact >= -5),
    }


def tables(rows):
    scores = []
    pairs = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Bad denominator " + tag)
        for k in METHODS:
            scores.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    **{m: sum(r["scores"][k][m] for r in g) for m in METRICS},
                }
            )
    for k, c in CONTRASTS:
        x = np.array(
            [[r["scores"][k][m] - r["scores"][c][m] for m in METRICS] for r in rows]
        )
        groups = cluster([r["group"] for r in rows], x)
        for m, t, (avg, lo, hi), a in zip(
            METRICS, x.T, interval(x), groups, strict=True
        ):
            if avg != a["delta_ppm"] or a["groups"] != 325:
                raise ValueError("Changed clusters")
            pairs.append(
                {
                    "method": k,
                    "control": c,
                    "metric": m,
                    "gain": int(sum(t > 0)),
                    "loss": int(sum(t < 0)),
                    "delta_ppm": avg,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                    "groups": a["groups"],
                    "graph_lo": a["lo_ppm"],
                    "graph_hi": a["hi_ppm"],
                }
            )
    return {
        "quadrant_scores.csv": scores,
        "quadrant_pairs.csv": pairs,
        "quadrant_gate.csv": [gate(scores, pairs)],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = [digest(root / k / "all/done.json") for k in src]
    p = src["quadrant_plans"][0]
    if not (
        hashes[1:] == HASHES
        and p["plan"] == digest(Path("docs/quadrant-plans.md"))
        and p["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and p["fit"] == digest(root / "quadrant_fit/all/done.json")
    ):
        raise ValueError("Stale comparison")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **signature(
                (
                    *SOURCES.values(),
                    "grade_typed_links",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                )
            ),
            **p["helpers"],
            **src["topology"][0]["helpers"],
        },
        "plan": p["plan"],
        "sources": hashes,
    }
    out = root / "quadrant_grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != meta or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed results")
        print("Verified regional comparison")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        h = [f[f"case_{i:03d}.json"] for _, f in src.values()]
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(evaluate(items, h, truth[i - 1]))
    t = {} if first else tables(rows)
    seal(out, meta, rows, first, t)
    for v in t.values():
        print(render(v[:15]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
