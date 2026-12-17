"""Evaluate utility of independent structural proposals on the common drawing model."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_redraw import ARMS, FAIL, METRICS
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

SUPPORT = {
    "all": 500,
    "missing": 303,
    "wrong": 184,
    "opportunity": 13,
    "unseen": 111,
    "novel": 42,
}
OUTCOMES = ("complete", "verified", "joint", "exact_joint", "incidence_verified")
CONTRAST = (
    "complete",
    "verified",
    "joint",
    "strict",
    "t2",
    "exact_verified",
    "exact_joint",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)
DRAW = "bda5fdecddf01506a39b4305f7ee23147906438168546edc83c55f15abf1f4ea"


def union(r, metric, src):
    def value(k):
        v = r[src][k]
        if src == "prior" and metric == "incidence_verified":
            return v["verified"] * v["incidence"]
        return v[metric]

    return max(value(k) for k in ARMS)


def changes(group, metric):
    base = [r["scores"]["joint"][metric] for r in group]
    new = [union(r, metric, "scores") for r in group]
    old = [union(r, metric, "prior") for r in group]
    result = {"metric": metric, "n": len(group), "either_redraw": sum(new)}
    for k, data in (("control", base), ("original", old)):
        result[k] = sum(data)
        result[k + "_gain"] = sum(x > y for x, y in zip(new, data, strict=True))
        result[k + "_loss"] = sum(x < y for x, y in zip(new, data, strict=True))
    return result


def decision(transfers):
    def count(tag, metric, key):
        (row,) = [v for v in transfers if v["support"] == tag and v["metric"] == metric]
        return row[key]

    a = count("opportunity", "incidence_verified", "either_redraw")
    b = count("all", "verified", "control_gain")
    return {
        "verified_graphs": a,
        "added_verified": b,
        "consider_selection": int(a >= 5 and b >= 10),
    }


def paired(rows):
    keys = [(k, m) for k in ARMS for m in CONTRAST]
    delta = np.array(
        [[r["scores"][k][m] - r["scores"]["joint"][m] for k, m in keys] for r in rows],
        dtype=float,
    )
    delta /= np.array([1e6 if m.endswith("_ppm") else 1 for k, m in keys])
    groups = cluster([r["group"] for r in rows], delta)
    results = []
    for (k, m), values, (avg, lo, hi), g in zip(
        keys, delta.T, interval(delta), groups, strict=True
    ):
        if g["groups"] != 325 or g["delta_ppm"] != avg:
            raise ValueError("Cluster drift")
        results.append(
            {
                "proposal": k,
                "metric": m,
                "higher": int(sum(values > 0)),
                "lower": int(sum(values < 0)),
                "delta_ppm": int(avg),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
                "groups": g["groups"],
                "group_lo": g["lo_ppm"],
                "group_hi": g["hi_ppm"],
            }
        )
    return results


def tables(rows):
    scores = []
    transfers = []
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag in r["tags"]]
        if len(group) != n:
            raise ValueError("Wrong strata")
        for k in ("joint", *ARMS):
            data = [r["scores"][k] for r in group]
            a = {
                m: sum(z[m] for z in data)
                for m in (*METRICS, *FAIL, "incidence", "incidence_verified")
            }
            if (
                sum(
                    a[m] for m in (*FAIL, "valid", "relation_rejected", "solver_failed")
                )
                != n
            ):
                raise ValueError("Uncounted failure")
            for name in ("iou_ppm", "f1_ppm"):
                a[name] = round(a[name] / n)
            scores.append({"support": tag, "proposal": k, "n": n, **a})
        for m in OUTCOMES:
            transfers.append({"support": tag, **changes(group, m)})
    if [
        scores[0][k] for k in ("complete", "verified", "joint", "iou_ppm", "f1_ppm")
    ] != [184, 115, 60, 740994, 769419]:
        raise ValueError("Changed Joint baseline")
    return {
        "redraw_scores.csv": scores,
        "redraw_transfers.csv": transfers,
        "redraw_pairs.csv": paired(rows),
        "redraw_decision.csv": [decision(transfers)],
    }


def run(root, published):
    private(root)
    src = root / "grade_redraw"
    m, index = inputs(src, "all", "grade_redraw")
    if (
        m["plan"] != digest(Path("docs/redraw-drafts.md"))
        or m["sources"]["redraw_drafts"] != DRAW
        or any(digest(root / k / "all/done.json") != v for k, v in m["sources"].items())
    ):
        raise ValueError("Changed grade")
    stamp = {
        "code": digest(Path(__file__)),
        "source_grade": digest(src / "all/done.json"),
        "plan": m["plan"],
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "grade_redraw",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                    "check_plan_evidence",
                )
            ),
        },
    }
    t = tables([checked(src, index, i) for i in range(1, 501)])
    out = root / "redraw_report"
    if published:
        old, _ = inputs(out, "all", Path(__file__).stem)
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed tables")
        print("Verified redraw comparison")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    finish(out, "all", {}, t)
    print(render(t["redraw_scores.csv"][:3]).decode())
    print(render(t["redraw_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
