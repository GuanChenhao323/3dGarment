"""Independent structural and request scoring for the directed role experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import CONTRAST, METRICS, SUPPORT, diagnostic
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_boundary_roles import SPEC

SOURCES = ("program", "measured")
LABELED = (*SOURCES, "program_loose", "measured_loose")
METHODS = ("joint", "latent", *LABELED)
PAIRINGS = (
    ("program", "joint"),
    ("program", "latent"),
    ("program", "measured"),
    ("program", "program_loose"),
    ("measured", "measured_loose"),
    ("program_loose", "measured_loose"),
)


def change(soft, hard):
    ok = "actions" in soft and "actions" in hard
    conflict = soft.get("conflicts", 0)
    if hard.get("conflicts", 0) or (
        "actions" in soft and not conflict and soft != hard
    ):
        raise ValueError("Constraint not isolated")
    different = ok and soft["picks"] != hard["picks"]
    return {
        "solved": int(ok),
        "endpoints": 2 * len(soft.get("stitches", [])),
        "conflicts": conflict,
        "affected": int(bool(conflict)),
        "named": int(different),
        "actions": int(ok and soft["actions"] != hard["actions"]),
        "requests_only": int(
            ok and not different and soft["operations"] != hard["operations"]
        ),
        "changed_panels": int(ok and soft["slots"] != hard["slots"]),
        "count": int(
            ok
            and (
                len(soft["slots"]) != len(hard["slots"])
                or len(soft["stitches"]) != len(hard["stitches"])
            )
        ),
    }


def evaluate(row, old, ref):
    target = structure(json.loads(ref["geometry_text"]))
    truth = expected(*reference(ref))
    plans = row["plans"]
    scores = {}
    rules = {}
    for method in METHODS:
        v = plans[method]
        r = tally(v, target, plans["joint"]["actions"])
        scores[method] = {k: r[k] for k in METRICS}
        if method == "joint" and any(
            r[k] != old["scores"]["joint"][k] for k in ("valid", "both", *CONTRAST)
        ):
            raise ValueError("Changed original")
        if method in LABELED:
            rules[method] = diagnostic(v, truth)
            for k in ("complete", "full_rule"):
                scores[method][k] = rules[method]["operations"][k]
    return dict(
        scores=scores,
        rules=rules,
        changes={m: change(plans[m + "_loose"], plans[m]) for m in SOURCES},
        **{k: old[k] for k in ("unseen", "novel", "group")},
    )


def decision(s, r):
    c = ("measured", "latent", "joint")

    def diff(g, m, k):
        return s[g, "program"][k] - s[g, m][k]

    graph = min(diff("all", m, "incidence") for m in c)
    new = min(diff("novel", m, "incidence") for m in c)
    complete = min(r["program"] - r[m] for m in ("measured", "program_loose"))
    match = diff("all", "joint", "exact")
    overall = int(graph >= 5 and match >= 0)
    novel = int(new >= 3 and diff("all", "joint", "incidence") >= 0)
    rule = int(complete >= 5 and match >= 0)
    return {
        "min_graph": graph,
        "min_novel": new,
        "min_complete": complete,
        "exact_delta": match,
        "overall": overall,
        "novel": novel,
        "rule": rule,
        "draw": int(any((overall, novel, rule))),
    }


def tables(rows):
    counts = {}
    totals = {}
    requests = []
    changes = []
    pairs = []
    for label, n in SUPPORT.items():
        g = [r for r in rows if label == "all" or r[label]]
        if len(g) != n:
            raise ValueError("Changed denominator")
        for m in METHODS:
            desc = {"support": label, "method": m, "n": n}
            counts[label, m] = {
                **desc,
                **{k: sum(r["scores"][m][k] for r in g) for k in METRICS},
            }
            if m in LABELED:
                for reader in ("operations", "mode"):
                    q = [r["rules"][m][reader] for r in g]
                    report = {
                        **desc,
                        "reader": reader,
                        **{k: sum(t[k] for t in q) for k in q[0]},
                    }
                    requests.append(report)
                    if label == "all" and reader == "operations":
                        totals[m] = report["full_rule"]
            if m in SOURCES:
                t = [r["changes"][m] for r in g]
                changes.append({**desc, **{k: sum(a[k] for a in t) for k in t[0]}})
        cols = [
            (a, b, k)
            for a, b in PAIRINGS
            for k in ("both", *CONTRAST, "complete", "full_rule")
            if k in g[0]["scores"][b]
        ]
        delta = np.array(
            [[r["scores"][a][k] - r["scores"][b][k] for a, b, k in cols] for r in g]
        )
        clusters = cluster([r["group"] for r in g], delta)
        for (a, b, k), c, (d, l, h), t in zip(
            cols, delta.T, interval(delta), clusters, strict=True
        ):
            if t["delta_ppm"] != d:
                raise ValueError("Different estimators")
            pairs.append(
                {
                    "support": label,
                    "method": a,
                    "control": b,
                    "metric": k,
                    "n": n,
                    "gain": int((c > 0).sum()),
                    "loss": int((c < 0).sum()),
                    "delta_ppm": int(d),
                    "lo_ppm": int(l),
                    "hi_ppm": int(h),
                    "groups": t["groups"],
                    "graph_lo": t["lo_ppm"],
                    "graph_hi": t["hi_ppm"],
                }
            )
    return {
        "role_cover_scores.csv": list(counts.values()),
        "role_cover_pairs.csv": pairs,
        "role_cover_rules.csv": requests,
        "role_cover_changes.csv": changes,
        "role_cover_decision.csv": [decision(counts, totals)],
    }


def run(root, paired, refs, first, published):
    private(root)
    p = root / "boundary_role_plans"
    q = root / "profile_grade"
    out = root / "boundary_role_grade"
    m, ff = inputs(p, "all", "plan_boundary_roles")
    old, of = inputs(q, "all", "grade_profile")
    if not (
        m["plans"] == digest(root / "plans/all/done.json")
        and m["paired"] == digest(paired / "paired.json")
        and m["spec"] == digest(SPEC)
        and m["fit"] == digest(root / "boundary_role_fit/all/done.json")
        and digest(q / "all/done.json")
        == "f626729be7e54aad9af039e66b3d183f8b29d2eaa5b7b66146a3e5b292d1a59c"
    ):
        raise ValueError("Wrong study")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **old["helpers"],
            **m["helpers"],
            **signature(
                (
                    "plan_boundary_roles",
                    "grade_typed_links",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "grade_conditional_links",
                    "cluster_plan_rules",
                    "grade_profile",
                    "compare_visible_repairs",
                    "score_coupled_images",
                    "summarize_visual_mates",
                    "check_plan_evidence",
                )
            ),
        },
        "plans": digest(p / "all/done.json"),
        "control": digest(q / "all/done.json"),
        "refs": digest(refs),
    }
    if published:
        before, idx = inputs(out, "all", Path(__file__).stem)
        if before != meta:
            raise ValueError("Stale grades")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = {
            "rank": i,
            "input": [ff[name], of[name]],
            **evaluate(checked(p, ff, i), checked(q, of, i), truth[i - 1]),
        }
        if published and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed result")
        rows.append(row)
    t = {} if first else tables(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Published table mismatch")
        print("Verified role choices, grades and five tables")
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
