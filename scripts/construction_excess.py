"""Measure signed material differences at independently matched seam addresses."""

import argparse
from pathlib import Path

import numpy as np
from audit_construction_anchor import CATEGORIES, NEUTRAL, OUTPUT
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from free_boundary_lengths import restore
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import pair
from score_stitch_program import parse_output, reference
from score_stitch_vertex import compare
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

ANCHOR = "2bf5ba09edeb3ec09f511554a6bff49b4b46fbe4532dd7d3ef3e73a43a5a08f2"
SOURCES = {
    "construction_anchor": "audit_construction_anchor",
    "typed_construction": "draw_typed_construction",
    "neutral_grade": "grade_neutral_joint",
}
STAGES = ("pre", "post")
ARMS = ("early", "no_ease")
METRICS = ("excess", "edge", "mean")
GROUPS = ("all", "complete", "full_program", "ease", "large_ease", *CATEGORIES)


def errors(a, b, u, v):
    # Integer nanometres avoid changing the sign of a paired effect by float addition.
    x, y = a - u, b - v
    z = (abs(x - y), (abs(x) + abs(y)) / 2, abs(x + y) / 2)
    return [round(t * 1e6) for t in z]


def evaluate(anchor, p, n, gt):
    t = n["proof"]["initial"]
    ops = t["ops"]
    address = {pair(*o[1:3]): j for j, o in enumerate(ops)}
    if len(address) != len(anchor["categories"]):
        raise ValueError("Changed correspondence")
    shapes = {}
    for k in ARMS:
        item = p["entries"][p["owners"][k]]
        obj = item["drawing"]["geometry"]
        x = parse_output(compact(obj), "geometry")[0]
        y = restore(x, **item["solution"]["step"])
        for tag, s in zip(STAGES, (x, y), strict=True):
            if sorted(compare(s, ops)) != anchor["scores"][k][tag]:
                raise ValueError("Changed lengths")
            shapes[tag, k] = s
    data = []
    for s, match in zip(obj["stitches"], t["correspondence"], strict=True):
        if match["source"] == "unmatched":
            continue
        a, b = map(tuple, s[:2])
        i = address.pop(pair(a, b))
        u, v = [gt.edge(tuple(k)).length() for k in match["gt"]]
        tags = ["all", anchor["categories"][i]]
        if anchor["complete"]:
            tags.append("complete")
        if anchor["correct"]:
            tags.append("full_program")
        if ops[i][0] == "ease":
            tags.append("ease")
            if abs(u - v) > 3:
                tags.append("large_ease")
        e = [
            [
                errors(
                    shapes[tag, k].edge(a).length(),
                    shapes[tag, k].edge(b).length(),
                    u,
                    v,
                )
                for k in ARMS
            ]
            for tag in STAGES
        ]
        data.append(
            {"index": i, "tags": tags, "target": round(abs(u - v) * 1e6), "errors": e}
        )
    if address:
        raise ValueError("Unaccounted pairs")
    return {"group": n["exact"], "events": data}


def tables(rows):
    totals = []
    paired = []
    for group in GROUPS:
        counts = []
        target = 0
        measurements = []
        for r in rows:
            z = [v for v in r["events"] if group in v["tags"]]
            target += sum(e["target"] for e in z)
            counts.append(len(z))
            measurements.append(
                np.array([e["errors"] for e in z], dtype=np.int64)
                .reshape(-1, 2, 2, 3)
                .sum(0)
            )
        x = np.stack(measurements)
        total = x.sum(0)
        if len(rows) != 500 or (group == "all" and sum(counts) != 10138):
            raise ValueError("Changed denominator")
        for i, stage in enumerate(STAGES):
            for j, k in enumerate(ARMS):
                totals.append(
                    {
                        "support": group,
                        "stage": stage,
                        "method": k,
                        "designs": sum(n > 0 for n in counts),
                        "matched": sum(counts),
                        "target_nm": target,
                        **{
                            m + "_nm": int(total[i, j, t])
                            for t, m in enumerate(METRICS)
                        },
                    }
                )
        if group != "all":
            continue
        d = (x[:, :, 0] - x[:, :, 1]).reshape(len(x), -1) / 1e6
        pooled = cluster([r["group"] for r in rows], d)
        for j, (t, (mean, lo, hi), a) in enumerate(
            zip(d.T, interval(d), pooled, strict=True)
        ):
            if a["groups"] != 325 or int(mean) != a["delta_ppm"]:
                raise ValueError("Changed group weights")
            paired.append(
                {
                    "stage": STAGES[j // 3],
                    "metric": METRICS[j % 3],
                    "n": len(rows),
                    "better": int(sum(t < 0)),
                    "worse": int(sum(t > 0)),
                    "delta_nm": int(mean),
                    "lo_nm": int(lo),
                    "hi_nm": int(hi),
                    "groups": a["groups"],
                    "group_lo_nm": a["lo_ppm"],
                    "group_hi_nm": a["hi_ppm"],
                }
            )
    excess = paired[3]
    bound = max(excess["hi_nm"], excess["group_hi_nm"]) < 0
    no_loss = total_edge_difference(totals) <= 0
    return {
        "excess_totals.csv": totals,
        "excess_pairs.csv": paired,
        "excess_gate.csv": [
            {
                "intervals": int(bound),
                "edges": int(no_loss),
                "proceed": int(bound and no_loss),
            }
        ],
    }


def total_edge_difference(totals):
    v = {
        r["method"]: r["edge_nm"]
        for r in totals
        if r["stage"] == "post" and r["support"] == "all"
    }
    return v["early"] - v["no_ease"]


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = [digest(root / k / "all/done.json") for k in src]
    n = src["neutral_grade"][0]
    if (
        h != [ANCHOR, OUTPUT, NEUTRAL]
        or n["paired"] != digest(paired / "paired.json")
        or n["refs"] != digest(refs)
    ):
        raise ValueError("Stale inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **src["construction_anchor"][0]["helpers"],
            **signature(
                (*SOURCES.values(), "cluster_plan_rules", "summarize_visual_mates")
            ),
        },
        "sources": h,
        "plan": digest(Path("docs/construction-excess.md")),
    }
    out = root / "construction_excess"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed totals")
        print("Verified realized differences")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        a, p, b = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(
            a["input"][k] != sig[k] for k in ("typed_construction", "neutral_grade")
        ):
            raise ValueError("Unpaired change")
        result = evaluate(a, p, b, reference(truth[i - 1])[0])
        rows.append({"rank": i, "input": sig, **result})
        if i % 100 == 0:
            print("measured", i, flush=True)
    t = {} if first else tables(rows)
    seal(out, stamp, rows, first, t)
    if not first:
        print(render(t["excess_pairs.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
