"""Compare local context votes on two fixed generated graph selections."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, rings
from audit_seam_menus import SEALED
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_seam_probability import evaluate
from grade_typed_links import METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_address_neighbors import CHOICE, MODES, PLANNERS, SPEC
from predict_stitch_program import digest
from rank_seam_probability import PLANS
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

PRED = "6ecf14b99408bb2d283b450557ab48b8083bfc435a317464d70f4e3b043a5309"
TEST = ("kind", "donor", "full")


def tables(rows):
    counts = []
    pairs = []
    for planner in PLANNERS:
        for tag, n in SUPPORT.items():
            g = [r["scores"][planner] for r in rows if tag == "all" or r[tag]]
            if len(g) != n:
                raise ValueError("Size")
            for m in MODES:
                counts.append(
                    {
                        "planner": planner,
                        "support": tag,
                        "method": m,
                        "n": n,
                        **{k: sum(t[m][k] for t in g) for k in ("oriented", *TEST)},
                    }
                )
            spec = [(m, k) for m in MODES if m != "sum" for k in TEST]
            delta = np.array([[r["sum"][k] - r[m][k] for m, k in spec] for r in g])
            pooled = cluster(
                [r["group"] for r in rows if tag == "all" or r[tag]], delta
            )
            for (m, k), col, (avg, lo, hi), t in zip(
                spec, delta.T, interval(delta), pooled, strict=True
            ):
                if avg != t["delta_ppm"]:
                    raise ValueError("Interval drift")
                pairs.append(
                    {
                        "planner": planner,
                        "support": tag,
                        "control": m,
                        "metric": k,
                        "n": n,
                        "gain": int(sum(col > 0)),
                        "loss": int(sum(col < 0)),
                        "delta_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "groups": t["groups"],
                        "graph_lo": t["lo_ppm"],
                        "graph_hi": t["hi_ppm"],
                    }
                )
    scores = {(r["support"], r["method"]): r for r in counts if r["planner"] == "joint"}
    total = scores["all", "sum"]["full"]
    ok = (
        total >= scores["all", "vote"]["full"] + 5
        and all(total > scores["all", m]["full"] for m in ("context", "image", "shift"))
        and scores["unseen", "sum"]["full"] >= scores["unseen", "vote"]["full"]
        and scores["novel", "sum"]["kind"] >= 1
    )
    return {
        "contextvote_counts.csv": counts,
        "contextvote_pairs.csv": pairs,
        "contextvote_gate.csv": [{"advance": int(ok)}],
    }


def run(root, paired, refs, first, published):
    private(root)
    p = root / "edge_budget_plans"
    q = root / "seam_mass_grade"
    s = root / "address_neighbors"
    _, af = inputs(p, "all", "rank_edge_budgets")
    b, bf = inputs(q, "all", "grade_seam_probability")
    c, cf = inputs(s, "all", "predict_address_neighbors")
    if not (
        digest(p / "all/done.json") == PLANS == c["plans"]
        and digest(q / "all/done.json") == SEALED
        and digest(s / "all/done.json") == PRED
        and digest(paired / "paired.json") == b["paired"] == c["paired"]
        and digest(refs) == b["refs"]
        and c["spec"] == digest(SPEC)
        and c["choice"] == CHOICE
    ):
        raise ValueError("Source drift")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "pred": PRED,
        "grade": SEALED,
        "helpers": {
            **b["helpers"],
            **c["helpers"],
            **signature(
                (
                    "grade_seam_probability",
                    "audit_seam_menus",
                    "predict_address_neighbors",
                )
            ),
        },
    }
    out = root / "address_neighbors_grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Score inputs drift")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        ref = truth[i - 1]
        plan = checked(p, af, i)
        old = checked(q, bf, i)
        pred = checked(s, cf, i)
        key = f"case_{i:03d}.json"
        if pred["input"] != old["input"][:2] or pred["input"][0] != af[key]:
            raise ValueError("Design mismatch")
        target = structure(json.loads(ref["geometry_text"]))
        ring = rings(annotated(target, truth=expected(*reference(ref))), True)
        scores = {}
        cache = {}
        for k in PLANNERS:
            j = pred["pick"][k]
            if j != old["pick"][k]:
                raise ValueError("Selection drift")
            if j not in cache:
                z = old["options"][j]
                baseline = {u: z[u] for u in METRICS}
                cache[j] = {
                    m: evaluate(
                        {**plan["candidates"][j], "codes": {"procedure": ops}},
                        baseline,
                        target,
                        ring,
                    )
                    for m, ops in pred["codes"][str(j)].items()
                }
            scores[k] = cache[j]
            if scores[k]["vote"] != old["scores"][k]:
                raise ValueError("Baseline drift")
        row = {
            "rank": i,
            "input": [cf[key], bf[key]],
            "scores": scores,
            **{k: old[k] for k in ("group", "unseen", "novel")},
        }
        if published and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Score drift")
        rows.append(row)
    t = {} if first else tables(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Aggregate drift")
        print("Verified fixed structure and all address votes")
        return
    seal(out, meta, rows, first, t)
    for k in t:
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
