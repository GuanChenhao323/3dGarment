"""Grade fixed-weight caption effects and account for graph changes on disjoint strata."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_silent_caption import METHODS, OLD, SPEC
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

ORIGINAL = "ac5e2f54710931931e96edc72f2b9e34159c8f7891218230fa74b37c9cc2d5ef"
NORMALIZED = "15324e2b91621187ab66abf55c48866cefd33b8acd621712d4f609be044f2203"
STRATA = {"all": 500, "familiar": 389, "boundary": 69, "novel": 42}
USABLE = ("joint", "silent", "caption", "transfer")
PAIRS = (
    ("caption", "silent"),
    ("silent", "joint"),
    ("caption", "joint"),
    ("caption", "shift"),
    ("transfer", "joint"),
    ("transfer", "caption"),
    ("transfer", "placebo"),
)
TARGETS = ("incidence", "exact", "stitches")


def evaluate(pred, old, cache, ref):
    tags = old["tags"]
    if not (
        old["input"]["caption_topology_plans"] == pred["input"]
        and old["group"] == cache["group"]
        and ("available" in tags) == pred["available"]
        and ("novel" in tags) == bool(cache["novel"])
        and ("unseen" in tags) == bool(cache["unseen"])
        and (not cache["novel"] or cache["unseen"])
    ):
        raise ValueError("Inconsistent image or membership")
    t = structure(json.loads(ref["geometry_text"]))
    plans = pred["plans"]
    if not pred["available"] and (
        plans["caption"] != plans["silent"]
        or plans["caption"] != plans["shift"]
        or not plans["joint"] == plans["transfer"] == plans["placebo"]
    ):
        raise ValueError("Missing input changed a plan")
    results = {}
    for k in METHODS:
        v = tally(plans[k], t, plans["joint"]["actions"])
        if k in old["scores"] and any(v[m] != old["scores"][k][m] for m in METRICS):
            raise ValueError("Changed historical grade")
        if k == "joint" and any(v[m] != cache["scores"][k][m] for m in METRICS):
            raise ValueError("Wrong image model")
        results[k] = {m: v[m] for m in (*METRICS, "fewer", "extra")}
    tag = "novel" if cache["novel"] else "boundary" if cache["unseen"] else "familiar"
    return {
        "tag": tag,
        "group": old["group"],
        "available": pred["available"],
        "scores": results,
        "cache": cache["scores"]["cache"]["incidence"],
    }


def diagnostic(rows):
    values = []
    for r in rows:
        b = {k: bool(z["incidence"]) for k, z in r["scores"].items()}
        j, s, c, t = b["joint"], b["silent"], b["caption"], b["transfer"]
        h = r["cache"]
        union = any(b[k] for k in USABLE)
        values.append(
            {
                "joint_miss": int(not j),
                "direct_rescue": int(not j and not s and c),
                "training_rescue": int(not j and s and c),
                "silent_only": int(s and not c),
                "silent_unique": int(s and not (j or c or t or h)),
                "caption_unique": int(c and not (j or s or t or h)),
                "transfer_unique": int(t and not (j or c or s or h)),
                "cache_loss": int(j and not h),
                "cache_loss_caption": int(j and not h and c),
                "cache_loss_direct": int(j and not h and c and not s),
                "either_image": int(j or s or h),
                "joint_or_caption": int(j or c),
                "union": int(union or h),
                "miss_all": int(not (union or h)),
            }
        )
    z = {k: sum(v[k] for v in values) for k in values[0]}
    if (
        z["joint_or_caption"]
        != len(rows) - z["joint_miss"] + z["direct_rescue"] + z["training_rescue"]
    ):
        raise ValueError("Bad decomposition")
    return z


def decision(totals):
    def diff(tag, k, metric="incidence"):
        return totals[tag, "transfer"][metric] - totals[tag, k][metric]

    v = {
        "vs_joint": diff("all", "joint"),
        "vs_caption": diff("all", "caption"),
        "vs_placebo": diff("all", "placebo"),
        "exact": diff("all", "joint", "exact"),
        "boundary": diff("boundary", "joint"),
        "novel": diff("novel", "joint"),
    }
    return {
        **v,
        "draw": int(
            min(v["vs_joint"], v["vs_caption"]) >= 5
            and v["vs_placebo"] > 0
            and min(v["exact"], v["boundary"], v["novel"]) >= 0
        ),
    }


def tables(rows):
    totals = {}
    pairs = []
    coverage = []
    for tag, n in STRATA.items():
        group = [r for r in rows if tag == "all" or r["tag"] == tag]
        if len(group) != n:
            raise ValueError("Wrong support")
        for selected in (False, True):
            g = [r for r in group if not selected or r["available"]]
            if (
                selected
                and tag in ("all", "novel")
                and len(g) != {"all": 337, "novel": 23}[tag]
            ):
                raise ValueError("Changed availability")
            label = tag + ("_text" if selected else "")
            info = {"support": label, "n": len(g)}
            coverage.append({**info, **diagnostic(g)})
            for k in METHODS:
                scores = [r["scores"][k] for r in g]
                totals[label, k] = {
                    **info,
                    "method": k,
                    **{m: sum(s[m] for s in scores) for m in scores[0]},
                }
            cols = [(a, b, k) for a, b in PAIRS for k in TARGETS]
            delta = np.array(
                [[r["scores"][a][k] - r["scores"][b][k] for a, b, k in cols] for r in g]
            )
            if not np.array_equal(delta[:, :3] + delta[:, 3:6], delta[:, 6:9]):
                raise ValueError("Attribution mismatch")
            blocks = cluster([r["group"] for r in g], delta)
            for (a, b, k), v, (d, l, h), q in zip(
                cols, delta.T, interval(delta), blocks, strict=True
            ):
                if q["delta_ppm"] != d:
                    raise ValueError("Different estimates")
                pairs.append(
                    dict(
                        **info,
                        method=a,
                        control=b,
                        metric=k,
                        gain=int((v > 0).sum()),
                        loss=int((v < 0).sum()),
                        delta_ppm=int(d),
                        lo_ppm=int(l),
                        hi_ppm=int(h),
                        groups=q["groups"],
                        graph_lo=q["lo_ppm"],
                        graph_hi=q["hi_ppm"],
                    )
                )
    return {
        "silent_scores.csv": list(totals.values()),
        "silent_changes.csv": pairs,
        "silent_coverage.csv": coverage,
        "silent_decision.csv": [decision(totals)],
    }


def run(root, paired, refs, first, published):
    private(root)
    p = root / "silent_plans"
    q = root / "caption_topology_grade_v2"
    u = root / "normalization_grade"
    out = root / "silent_grade"
    a, f = inputs(p, "all", "plan_silent_caption")
    b, g = inputs(q, "all", "grade_caption_topology")
    c, h = inputs(u, "all", "grade_graph_normalization")
    if not (
        a["original"] == b["sources"]["caption_topology_plans"] == OLD
        and a["spec"] == digest(SPEC)
        and digest(q / "all/done.json") == ORIGINAL
        and digest(u / "all/done.json") == NORMALIZED
        and a["paired"] == digest(paired / "paired.json")
        and c["refs"] == digest(refs)
    ):
        raise ValueError("Wrong sources")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **c["helpers"],
            **signature(
                (
                    "plan_silent_caption",
                    "grade_graph_normalization",
                    "grade_caption_topology",
                    "grade_conditional_links",
                    "score_coupled_images",
                    "summarize_visual_mates",
                    "cluster_plan_rules",
                    "check_plan_evidence",
                )
            ),
        },
        "plans": digest(p / "all/done.json"),
        "original": ORIGINAL,
        "normalized": NORMALIZED,
        "refs": digest(refs),
    }
    if published:
        prev, files = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Stale analysis")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = dict(
            rank=i,
            input=[f[name], g[name], h[name]],
            **evaluate(
                checked(p, f, i), checked(q, g, i), checked(u, h, i), truth[i - 1]
            ),
        )
        if published and checked(out, files, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Score mismatch")
        rows.append(row)
    reports = {} if first else tables(rows)
    if published:
        for k, v in reports.items():
            if (
                not render(v)
                == (out / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Published table changed")
    else:
        seal(out, meta, rows, first, reports)
    for k in reports:
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
