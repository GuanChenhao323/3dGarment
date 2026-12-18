"""Score fixed repeats with the image as the resampling unit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_interface_drawings import STRUCTURE
from grade_typed_links import METRICS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_interface_plans import ARMS, PLAN, SEEDS
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

ALL = (1212, *SEEDS)


def evaluate(a, g, ref, sig):
    target = structure(json.loads(ref["geometry_text"]))
    if not (
        a["input"] == g["input"][0]
        and a["rank"] == g["rank"]
        and g["group"]
        == hashlib.sha256(repr(contour_key(*target)).encode()).hexdigest()
    ):
        raise ValueError("Unpaired prediction")
    scores = {f"{k}_1212": g["scores"][k] for k in ARMS}
    for seed in SEEDS:
        for arm in ARMS:
            k = f"{arm}_{seed}"
            p = a["plans"][k]
            z = compare(shape(p["actions"]) if "actions" in p else None, target)
            scores[k] = {m: z[m] for m in METRICS}
    return {
        "rank": g["rank"],
        "group": g["group"],
        "tags": g["tags"],
        "input": sig,
        "scores": scores,
    }


def difference(rows, metric):
    return np.array(
        [
            [
                r["scores"][f"vertical_{seed}"][metric]
                - r["scores"][f"replay_{seed}"][metric]
                for seed in ALL
            ]
            for r in rows
        ]
    )


def decision(scores, means):
    fits = [
        r
        for r in scores
        if r["support"] == "all" and r["metric"] == "incidence" and r["seed"] in SEEDS
    ]
    if len(fits) != 2:
        raise ValueError("Missing fit")
    d = {r["metric"]: r for r in means if r["support"] == "all"}
    low = min(d["incidence"][k] for k in ("lo_ppm", "group_lo"))
    net = min(r["vertical"] - r["replay"] for r in fits)
    exact = d["exact"]["delta_ppm"]
    return {
        "worst_repeat": net,
        "lower_ppm": low,
        "exact_ppm": exact,
        "consistent": int(min(net, low) > 0 and exact >= 0),
    }


def tables(rows):
    scores = []
    means = []
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        g = [r for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Wrong cohort")
        values = []
        for m in METRICS:
            x = difference(g, m)
            values.append(x.mean(axis=1))
            for seed, t in zip(ALL, x.T, strict=True):
                a = {k: sum(r["scores"][f"{k}_{seed}"][m] for r in g) for k in ARMS}
                scores.append(
                    {
                        "support": tag,
                        "metric": m,
                        "n": n,
                        "seed": seed,
                        **a,
                        "gain": int(sum(t > 0)),
                        "loss": int(sum(t < 0)),
                    }
                )
        delta = np.stack(values, axis=1)
        by_group = cluster([r["group"] for r in g], delta)
        for m, (avg, lo, hi), b in zip(METRICS, interval(delta), by_group, strict=True):
            if avg != b["delta_ppm"] or (tag == "all" and b["groups"] != 325):
                raise ValueError("Changed groups")
            means.append(
                {
                    "support": tag,
                    "metric": m,
                    "n": n,
                    "delta_ppm": int(avg),
                    "lo_ppm": int(lo),
                    "hi_ppm": int(hi),
                    "groups": b["groups"],
                    "group_lo": b["lo_ppm"],
                    "group_hi": b["hi_ppm"],
                }
            )
    return {
        "swap_seeds.csv": scores,
        "swap_means.csv": means,
        "swap_consistency.csv": [decision(scores, means)],
    }


def run(root, paired, refs, first, published):
    private(root)
    pred = root / "swap_seed_plans"
    base = root / "swap_checked"
    out = root / "swap_seed_grade"
    p, idx = inputs(pred, "all", "repeat_interface_plans")
    a, b = inputs(base, "all", "grade_interface_swaps")
    if not (
        digest(base / "all/done.json") == STRUCTURE
        and a["pred"] == p["plans"]
        and a["refs"] == digest(refs)
        and p["paired"] == digest(paired / "paired.json")
        and p["plan"] == digest(PLAN)
        and p["fit"] == digest(root / "swap_seed_fit/all/done.json")
    ):
        raise ValueError("Stale predictions")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": [STRUCTURE, digest(pred / "all/done.json")],
        "helpers": {
            **p["helpers"],
            **a["helpers"],
            **signature(
                (
                    "repeat_interface_plans",
                    "grade_interface_swaps",
                    "grade_interface_drawings",
                )
            ),
        },
        "plan": p["plan"],
    }
    if published:
        old, files = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed inputs")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        r = evaluate(
            checked(pred, idx, i),
            checked(base, b, i),
            truth[i - 1],
            [idx[name], b[name]],
        )
        if published and checked(out, files, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Wrong assessment")
        rows.append(r)
    t = {} if first else tables(rows)
    if published:
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Different summary")
        print("Verified both repeat fits and tables")
        return
    seal(out, meta, rows, first, t)
    for v in t.values():
        print(render(v[:8]).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
