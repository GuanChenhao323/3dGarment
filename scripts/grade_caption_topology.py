"""Paired development audit after plan generation, including missing descriptions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from decode_caption_topology import METHODS
from decode_quadrant_plans import MIXED
from draw_port_stream import checked
from grade_port_balance import PRIOR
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
from train_caption_topology import PLAN

SOURCES = {
    "caption_topology_plans": "decode_caption_topology",
    "plans": "plan_conditional_links",
    "quadrant_grade": "grade_quadrant_plans",
    "topology": "grade_conditional_links",
}
SUBSETS = {**SUPPORT, "available": 337, "missing": 51, "unqueried": 112}
CONTROLS = ("joint", "shuffled", "shift")


def source_tag(i, present):
    if not 1 <= i <= 500 or (present and i <= 112):
        raise ValueError("Outside description cache")
    return "available" if present else "missing" if i > 112 else "unqueried"


def description_tags(tags, tag):
    # Earlier pool experiments use "missing" for a candidate class.
    return [k for k in tags if k in SUPPORT] + [tag]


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
        raise ValueError("Misaligned examples")
    tag = source_tag(pred["rank"], pred["available"])
    if tag != "available" and any(
        pred[k]["caption"] != pred[k]["shift"] for k in ("plans", "logits")
    ):
        raise ValueError("Unchanged input drift")
    scores = {}
    for k in METHODS:
        p = pred["plans"][k]
        a = compare(shape(p["actions"]) if "actions" in p else None, target)
        scores[k] = {m: a[m] for m in METRICS}
    if scores["joint"] != prev["scores"]["mixed"]:
        raise ValueError("Baseline drift")
    return {
        "tags": description_tags(prev["tags"], tag),
        "group": group,
        "scores": scores,
    }


def gate(scores):
    def excess(tag):
        return scores[tag, "caption"]["incidence"] - max(
            scores[tag, k]["incidence"] for k in CONTROLS
        )

    def delta(tag, m):
        return scores[tag, "caption"][m] - scores[tag, "joint"][m]

    novel = delta("novel", "incidence")
    outside = scores["outside", "caption"]["incidence"]
    return {
        "draw": int(
            excess("all") > 0
            and novel >= 0
            and min(delta("all", m) for m in ("oriented", "exact")) >= 0
        ),
        "coverage": int(novel >= 3 and outside >= 2 and excess("novel") > 0),
        "above_best": excess("all"),
        "novel_delta": novel,
        "outside": outside,
    }


def contrasts(tag, rows, control):
    x = np.array(
        [
            [r["scores"]["caption"][m] - r["scores"][control][m] for m in METRICS]
            for r in rows
        ]
    )
    groups = cluster([r["group"] for r in rows], x)
    for m, t, (avg, lo, hi), g in zip(METRICS, x.T, interval(x), groups, strict=True):
        if avg != g["delta_ppm"] or (tag == "all" and g["groups"] != 325):
            raise ValueError("Wrong clusters")
        yield {
            "support": tag,
            "control": control,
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


def tables(rows):
    scores = {}
    pairs = []
    for tag, n in SUBSETS.items():
        part = [r for r in rows if tag in r["tags"]]
        if len(part) != n:
            raise ValueError("Wrong support")
        for k in METHODS:
            scores[tag, k] = {
                "support": tag,
                "method": k,
                "n": n,
                "with_text": sum("available" in r["tags"] for r in part),
                **{m: sum(r["scores"][k][m] for r in part) for m in METRICS},
            }
        if tag in (
            "all",
            "novel",
            "unseen",
            "outside",
            "available",
            "missing",
            "unqueried",
        ):
            for control in CONTROLS:
                pairs.extend(contrasts(tag, part, control))
    return {
        "caption_topology_scores.csv": list(scores.values()),
        "caption_topology_pairs.csv": pairs,
        "caption_topology_gate.csv": [gate(scores)],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    p = src["caption_topology_plans"][0]
    if not (
        hashes["plans"] == MIXED == p["baseline"]
        and hashes["quadrant_grade"] == PRIOR
        and p["plan"] == digest(PLAN)
        and p["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and p["fit"] == digest(root / "caption_topology_fit/all/done.json")
    ):
        raise ValueError("Changed comparison")
    out = root / "caption_topology_grade_v2"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **src["quadrant_grade"][0]["helpers"],
            **p["helpers"],
            **signature(
                (
                    "grade_port_balance",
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
        print("Verified caption comparison")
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
