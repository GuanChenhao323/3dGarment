"""Check blind regional recombinations and transfers after all proposals are sealed."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from cover_quadrant_plans import GRADE, PRED
from draw_port_stream import checked
from grade_quadrant_plans import METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from pool_quadrant_plans import POLICIES
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

SOURCES = {
    "quadrant_pool": "pool_quadrant_plans",
    "quadrant_grade": "grade_quadrant_plans",
    "quadrant_cover": "cover_quadrant_plans",
}
COVER = "a789df5b6d6654697c04b77204e23e430845778a6c13023b3ca93bdce5b872bc"
POOL = "47495f427576cfda22170873a943c8b40e9f228053f68c21d03b7edce5b2080b"
METHODS = tuple(k + s for k in POLICIES for s in ("_whole", ""))


def grade(items, h, ref):
    p, g, b = items
    if not (
        p["input"] == g["input"][0] == b["input"][0]
        and b["input"][1] == h[1]
        and g["tags"] == b["tags"]
    ):
        raise ValueError("Different ranks")
    target = structure(json.loads(ref["geometry_text"]))
    tags = list(g["tags"])
    scope = b["counts"]["union"]
    tags.append(
        "whole" if scope["selected"] else "new" if scope["missed"] else "excluded"
    )
    scores = {}
    for k in METHODS:
        plan = p["plans"][k]
        s = compare(shape(plan["actions"]) if "actions" in plan else None, target)
        if s["incidence"] > scope["feasible"] or (
            k.endswith("_whole")
            and any(s[m] != g["scores"][plan["owner"]][m] for m in METRICS)
        ):
            raise ValueError("Changed support")
        scores[k] = {**{m: s[m] for m in METRICS}, "recombined": plan.get("new", 0)}
    return {
        "rank": p["rank"],
        "input": h,
        "scores": scores,
        "tags": tags,
        "group": g["group"],
    }


def gate(scores, pairs):
    def value(tag, k, m="incidence"):
        (r,) = [r for r in scores if r["method"] == k and r["support"] == tag]
        return r[m]

    (row,) = [
        r for r in pairs if r["method"] == "mixture" and r["metric"] == "incidence"
    ]
    test = {
        "intervals": min(row["lo_ppm"], row["graph_lo"]) > 0,
        "new": value("new", "mixture") >= 3,
        "signed": value("all", "mixture", "exact")
        >= max(177, value("all", "mixture_whole", "exact")),
        "novel": value("novel", "mixture") >= max(6, value("novel", "mixture_whole")),
        "total": value("all", "mixture") > 325,
    }
    return {k: int(v) for k, v in {**test, "advance": all(test.values())}.items()}


def tables(rows):
    scores = []
    pairs = []
    for tag, n in {**SUPPORT, "whole": 378, "new": 59, "excluded": 63}.items():
        g = [r for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Bad subset " + tag)
        for k in METHODS:
            scores.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    **{
                        m: sum(r["scores"][k][m] for r in g)
                        for m in (*METRICS, "recombined")
                    },
                }
            )
    for k in POLICIES:
        control = k + "_whole"
        x = np.array(
            [
                [r["scores"][k][m] - r["scores"][control][m] for m in METRICS]
                for r in rows
            ]
        )
        pooled = cluster([r["group"] for r in rows], x)
        for m, t, (avg, lo, hi), p in zip(
            METRICS, x.T, interval(x), pooled, strict=True
        ):
            if avg != p["delta_ppm"] or p["groups"] != 325:
                raise ValueError("Changed means")
            pairs.append(
                {
                    "method": k,
                    "control": control,
                    "metric": m,
                    "gain": int(sum(t > 0)),
                    "loss": int(sum(t < 0)),
                    "delta_ppm": avg,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                    "groups": p["groups"],
                    "graph_lo": p["lo_ppm"],
                    "graph_hi": p["hi_ppm"],
                }
            )
    return {
        "pool_scores.csv": scores,
        "pool_pairs.csv": pairs,
        "pool_gate.csv": [gate(scores, pairs)],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = [digest(root / k / "all/done.json") for k in src]
    m = src["quadrant_pool"][0]
    if not (
        hashes == [POOL, GRADE, COVER]
        and m["plans"] == PRED
        and m["plan"] == digest(Path("docs/quadrant-pool.md"))
        and m["paired"] == digest(paired / "paired.json")
        and read(root / "topology/protocol.json")["refs"] == digest(refs)
    ):
        raise ValueError("Stale inputs")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **signature(tuple(SOURCES.values())),
            **m["helpers"],
            **src["quadrant_grade"][0]["helpers"],
        },
        "sources": hashes,
        "plan": m["plan"],
    }
    out = root / "quadrant_pool_grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != meta or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Different results")
        print("Verified blind pool")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        h = [f[f"case_{i:03d}.json"] for _, f in src.values()]
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(grade(items, h, truth[i - 1]))
    t = {} if first else tables(rows)
    seal(out, meta, rows, first, t)
    if not first:
        for data in t.values():
            print(
                render(
                    [
                        r
                        for r in data
                        if r.get("support", "all") in ("all", "new", "novel")
                        and r.get("metric", "incidence") == "incidence"
                    ]
                ).decode()
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
