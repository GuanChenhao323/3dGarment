"""Evaluate immutable image plans and a separate named-address operation check."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import name, plan
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_conditional_links import tally
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected, score
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_typed_links import ARMS

SUPPORT = {"all": 500, "unseen": 111, "novel": 42}
METRICS = ("valid", "panels", "stitches", "both", "incidence", "oriented", "exact")
CONTRAST = ("incidence", "oriented", "exact")


def diagnostic(v, truth):
    stitches = []
    trace = []
    if "actions" in v:
        names, pairs, _ = plan(v["actions"])
        slots = {name(i): s for i, s in enumerate(v["slots"])}
        if (
            pairs != v["stitches"]
            or names != list(slots)
            or len(set(slots.values())) != len(names)
        ):
            raise ValueError("Changed stitch addresses")
        for i, (a, b, f) in enumerate(pairs):
            x, y = [(slots[p], e) for p, e in (a, b)]
            stitches.append((x, y, f))
            k = pair(x, y)
            if k in truth:
                trace.append(
                    {
                        "stitch": i,
                        "source": "gt_match",
                        "gt": [x, y],
                        "type": truth[k][0],
                    }
                )
            else:
                trace.append({"stitch": i, "source": "unmatched"})
    reports = {}
    passes = {}
    for reader in ("operations", "mode"):
        ops = []
        for (a, b, _), op in zip(stitches, v.get(reader, []), strict=True):
            if op == 0:
                ops.append(["seam_equal", a, b])
            else:
                kind, j, val = op
                if j not in (0, 1) or kind not in ("ease", "gather"):
                    raise ValueError("Invalid operation")
                ops.append([kind, (a, b)[j], (b, a)[j], val])
        passes[reader] = set()
        for op in ops:
            k = pair(*op[1:3])
            if k in truth:
                kind, donor, value, length = truth[k]
                if agreement(kind, value, length, op, donor).get("three"):
                    passes[reader].add(k)
        s = score(truth, stitches, ops, trace)
        if len(passes[reader]) != s["all"]["three"]:
            raise ValueError("Direction mismatch")
        reports[reader] = {
            k: s["all"][k]
            for k in (
                "target",
                "pred",
                "match",
                "side",
                "three",
                "complete",
                "full_rule",
            )
        }
        reports[reader].update(
            other_match=s["other_gather"]["match"],
            other_hits=s["other_gather"]["three"],
        )
    for reader, other in (("operations", "mode"), ("mode", "operations")):
        reports[reader]["unique_seams"] = len(passes[reader] - passes[other])
        reports[reader]["unique_designs"] = int(
            reports[reader]["full_rule"] and not reports[other]["full_rule"]
        )
    return reports


def evaluate(row, old, ref):
    tgt = structure(json.loads(ref["geometry_text"]))
    truth = expected(*reference(ref))
    base = row["plans"]["joint"]["actions"]
    scores = {}
    rules = {}
    for arm in ("joint", *ARMS):
        v = row["plans"][arm]
        raw = tally(v, tgt, base)
        scores[arm] = {k: raw[k] for k in METRICS}
        if arm == "joint":
            if any(
                raw[k] != old["scores"]["joint"][k]
                for k in ("valid", "both", *CONTRAST)
            ):
                raise ValueError("Different Joint outcomes")
        else:
            rules[arm] = diagnostic(v, truth)
    return {
        "scores": scores,
        "rules": rules,
        **{k: old[k] for k in ("group", "novel", "unseen")},
    }


def decision(scores, pairs):
    a = {r["method"]: r for r in scores if r["support"] == "all"}
    b = {r["method"]: r for r in scores if r["support"] == "novel"}
    novel = b["typed"]["incidence"] - b["joint"]["incidence"]
    order = b["typed"]["oriented"] - b["joint"]["oriented"]
    delta = a["typed"]["exact"] - a["joint"]["exact"]
    worst = a["typed"]["exact"] - max(
        a[m]["exact"] for m in ("joint", "shuffled", "marginal")
    )
    primary = [
        r
        for r in pairs
        if r["support"] == "all"
        and r["metric"] == "incidence"
        and r["control"] != "joint"
    ]
    assert len(primary) == 2
    return {
        "novel_gain": novel,
        "order_gain": order,
        "exact_change": delta,
        "worst_exact_change": worst,
        "draw": int((novel >= 3 and order > 0 and delta >= -5) or worst >= 5),
        "positive": int(all(min(r["lo_ppm"], r["graph_lo"]) > 0 for r in primary)),
    }


def tables(rows):
    scores = []
    rules = []
    pairs = []
    for label, n in SUPPORT.items():
        g = [r for r in rows if label == "all" or r[label]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Changed denominator")
        if not g:
            continue
        for m in ("joint", *ARMS):
            info = {"support": label, "method": m, "n": len(g)}
            scores.append(
                {**info, **{k: sum(r["scores"][m][k] for r in g) for k in METRICS}}
            )
            if m != "joint":
                for reader in ("operations", "mode"):
                    q = [r["rules"][m][reader] for r in g]
                    rules.append(
                        {
                            **info,
                            "reader": reader,
                            **{k: sum(s[k] for s in q) for k in q[0]},
                        }
                    )
            if m == "typed" or len(rows) != 500:
                continue
            delta = np.array(
                [
                    [r["scores"]["typed"][k] - r["scores"][m][k] for k in CONTRAST]
                    for r in g
                ]
            )
            pooled = cluster([r["group"] for r in g], delta)
            for k, col, (avg, lo, hi), t in zip(
                CONTRAST, delta.T, interval(delta), pooled, strict=True
            ):
                if avg != t["delta_ppm"]:
                    raise ValueError("Different estimator")
                pairs.append(
                    {
                        "support": label,
                        "control": m,
                        "metric": k,
                        "n": len(g),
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
    data = {"typed_scores.csv": scores, "typed_address.csv": rules}
    if pairs:
        data.update(
            {"typed_pairs.csv": pairs, "typed_decision.csv": [decision(scores, pairs)]}
        )
    return data


def run(root, paired, refs, first, published):
    private(root)
    p = root / "typed_draw"
    q = root / "profile_grade"
    meta, f = inputs(p, "all", "plan_typed_links")
    old, idx = inputs(q, "all", "grade_profile")
    if not (
        meta["plans"] == digest(root / "plans/all/done.json")
        and meta["plan"] == digest(Path("docs/typed-links.md"))
        and meta["fit"] == digest(root / "typed_fit/all/done.json")
        and meta["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Different predictions")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **old["helpers"],
            **meta["helpers"],
            **signature(
                (
                    "score_rule_recovery",
                    "score_stitch_program",
                    "grade_conditional_links",
                    "plan_typed_links",
                    "grade_profile",
                    "compare_visible_repairs",
                )
            ),
        },
        "draw": digest(p / "all/done.json"),
        "control": digest(q / "all/done.json"),
        "refs": digest(refs),
    }
    out = root / "typed_grade"
    if published:
        before, files = inputs(out, "all", Path(__file__).stem)
        if before != stamp:
            raise ValueError("Stale results")
        for k, table in tables([checked(out, files, i) for i in range(1, 501)]).items():
            if (
                render(table) != (out / "all" / k).read_bytes()
                or render(table) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed results")
        print("Verified typed link tables")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        filename = f"case_{i:03d}.json"
        row = checked(p, f, i)
        b = checked(q, idx, i)
        rows.append(
            {
                "rank": i,
                "input": [f[filename], idx[filename]],
                **evaluate(row, b, truth[i - 1]),
            }
        )
    data = tables(rows)
    seal(out, stamp, rows, first, data)
    print(render(data["typed_scores.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
