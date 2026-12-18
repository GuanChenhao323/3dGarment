"""Independent evaluation and paired contrasts for graph normalization."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_graph_normalization import BASE
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_graph_normalization import SPEC

CONTROL = "9b2a71058380696bc8d953e5c4eab0c1a792f5de16f6942fba4e8dd67ee14c6d"
METHODS = ("joint", "local", "cache")
PAIRS = (("cache", "joint"), ("cache", "local"), ("local", "joint"))


def evaluate(row, old, ref):
    t = structure(json.loads(ref["geometry_text"]))
    scores = {}
    for k in METHODS:
        v = tally(row["plans"][k], t, row["plans"]["joint"]["actions"])
        if k == "joint" and any(v[m] != old["scores"][k][m] for m in METRICS):
            raise ValueError("Changed control")
        scores[k] = {m: v[m] for m in (*METRICS, "changed", "fewer", "extra")}
        scores[k]["outside"] = row["outside"][k]
        if old["novel"] and v["incidence"] and not row["outside"][k]:
            raise ValueError("Cache contained novel graph")
    return dict(scores=scores, **{k: old[k] for k in ("novel", "group", "unseen")})


def decisions(summary):
    result = []
    for k, other, threshold, required in (
        ("cache", "local", 5, 3),
        ("local", "cache", 1, 1),
    ):

        def diff(g, metric, base, arm=k):
            return summary[g, arm][metric] - summary[g, base][metric]

        graph = diff("all", "incidence", "joint")
        new = diff("novel", "incidence", "joint")
        full = int(
            graph >= 5
            and diff("all", "incidence", other) >= threshold
            and diff("all", "exact", "joint") >= 0
        )
        novel = int(
            new >= 3 and diff("novel", "incidence", other) >= required and graph >= 0
        )
        result.append(
            {
                "method": k,
                "graph": graph,
                "new": new,
                "full": full,
                "novel": novel,
                "draw": max(full, novel),
            }
        )
    return result


def tables(rows):
    totals = {}
    changes = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n:
            raise ValueError("Changed denominator")
        for k in METHODS:
            v = [r["scores"][k] for r in g]
            totals[tag, k] = dict(
                support=tag, method=k, n=n, **{m: sum(y[m] for y in v) for m in v[0]}
            )
        cols = [
            (a, b, m)
            for a, b in PAIRS
            for m in ("panels", "stitches", "both", "incidence", "oriented", "exact")
        ]
        delta = np.array(
            [[r["scores"][a][m] - r["scores"][b][m] for a, b, m in cols] for r in g]
        )
        groups = cluster([r["group"] for r in g], delta)
        for (a, b, m), v, (d, l, h), z in zip(
            cols, delta.T, interval(delta), groups, strict=True
        ):
            if z["delta_ppm"] != d:
                raise ValueError("Estimator mismatch")
            changes.append(
                {
                    "support": tag,
                    "method": a,
                    "control": b,
                    "metric": m,
                    "n": n,
                    "gain": int((v > 0).sum()),
                    "loss": int((v < 0).sum()),
                    "delta_ppm": int(d),
                    "lo_ppm": int(l),
                    "hi_ppm": int(h),
                    "groups": z["groups"],
                    "graph_lo": z["lo_ppm"],
                    "graph_hi": z["hi_ppm"],
                }
            )
    return {
        "normalization_scores.csv": list(totals.values()),
        "normalization_pairs.csv": changes,
        "normalization_decision.csv": decisions(totals),
    }


def run(root, paired, refs, first, published):
    private(root)
    p = root / "normalization_plans"
    b = root / "boundary_role_grade"
    out = root / "normalization_grade"
    m, f = inputs(p, "all", "plan_graph_normalization")
    q, ff = inputs(b, "all", "grade_boundary_roles")
    if not (
        digest(b / "all/done.json") == CONTROL
        and m["base"] == BASE
        and m["spec"] == digest(SPEC)
        and m["paired"] == digest(paired / "paired.json")
        and q["refs"] == digest(refs)
        and m["fit"] == digest(root / "normalization_fit/all/done.json")
    ):
        raise ValueError("Wrong study")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **q["helpers"],
            **signature(
                (
                    "plan_graph_normalization",
                    "grade_boundary_roles",
                    "stitch_topology",
                    "score_prefix_beam",
                )
            ),
        },
        "plans": digest(p / "all/done.json"),
        "control": CONTROL,
        "refs": digest(refs),
    }
    if published:
        u, saved = inputs(out, "all", Path(__file__).stem)
        if u != meta:
            raise ValueError("Different grader")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = dict(
            rank=i,
            input=[f[name], ff[name]],
            **evaluate(checked(p, f, i), checked(b, ff, i), truth[i - 1]),
        )
        if published and checked(out, saved, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed grade")
        rows.append(row)
    reports = {} if first else tables(rows)
    if published:
        for k, v in reports.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Report mismatch")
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
