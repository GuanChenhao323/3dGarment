"""Test joint versus marginal decisions under one frozen sewing plan."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import draw_positions as draw
from experiments.structure import evaluate_walk as base
from experiments.structure import grade_position_drawings as prior
from experiments.structure import paired_positions as model
from sewable.gen.stitch_program import compact

GEN = "bf98adc2130ac8efb77bc1c60cd675d63ccd9fcec55fcd20816f96605c368bbc"
METHODS = ("partners", *model.ARMS)


def rows(root, paired, refs, ids):
    files = draw.archives(root, paired)
    path = root / model.STUDY / "execute"
    archive = draw.study.prior.check(path, GEN)
    folder = root / draw.study.STUDY / "grade"
    labels = draw.study.prior.check(folder, prior.DISCRETE)
    if read(folder / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Different references")
    truth = cohort(paired, refs)
    for i in ids:
        p = draw.plans(files, i)["partners"]
        gen = checked(path, archive, i)
        g = checked(folder, labels, i)
        key = f"case_{i:03d}.json"
        if g["input"] != gen["input"] or gen["input"] != files[1][1][key]:
            raise ValueError("Unpaired images")
        t = truth[i - 1]
        target = annotated(
            structure(json.loads(t["geometry_text"])), truth=expected(*reference(t))
        )
        fixed = rings(target, False)
        order = rings(target, True)
        old = g["scores"]["partners"]
        scores = {}
        plans = {"partners": p, **gen["plans"]}
        for m, q in plans.items():
            if (
                draw.study.ranked(named(q)) != draw.study.ranked(named(p))
                or q["operations"] != p["operations"]
            ):
                raise ValueError("Order changed")
            a = annotated(named(q), ops=q["operations"])
            loose = match(rings(a, True), order)
            strict = match(rings(a, False), fixed)
            if (int(loose > 0), int(loose == 4)) != (
                old["oriented"],
                old["full"],
            ) or strict > loose:
                raise ValueError("Inconsistent scores")
            scores[m] = {
                "changed": int(q["actions"] != p["actions"]),
                "exact": int(strict > 0),
                "common": int(strict == 4),
                "fallback": q["fallback"],
            }
        if any(scores["partners"][k] != old[k] for k in ("exact", "common")):
            raise ValueError("Baseline drift")
        d = gen["detail"]
        yield {
            "rank": i,
            "input": archive[key],
            "scores": scores,
            "covered": int(bool(d)),
            "pairs": len(d),
            "outside": sum(v["outside"] for v in d),
            "divergent": sum(v["differ"] for v in d),
            "different": int(plans["joint"]["actions"] != plans["separate"]["actions"]),
            **{k: g[k] for k in ("unseen", "novel", "new", "group")},
        }


def decision(results):
    a = results["all", "joint"]
    return {
        "advance": int(
            all(
                a["exact"] >= b["exact"] + 5 and a["common"] >= b["common"]
                for (s, m), b in results.items()
                if s == "all" and m != "joint"
            )
        ),
        "agree": int(a["different"] <= 5),
        "visual_gain": int(
            max(a["exact"], results["all", "separate"]["exact"])
            >= results["all", "partners"]["exact"] + 5
        ),
    }


def tables(result):
    summary = {}
    pairs = []
    metrics = ("exact", "common")
    for tag, n in {**SUPPORT, "new": 89}.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Wrong support")
        values = {}
        for m in METHODS:
            scores = [r["scores"][m] for r in sub]
            summary[tag, m] = {
                "support": tag,
                "method": m,
                "n": n,
                **{k: sum(r[k] for r in scores) for k in scores[0]},
                **{
                    k: sum(r[k] for r in sub)
                    for k in ("covered", "pairs", "outside", "divergent", "different")
                },
            }
            values[m] = np.array([[v[k] for k in metrics] for v in scores])
        for a, b in [("joint", m) for m in METHODS if m != "joint"] + [
            ("separate", "partners")
        ]:
            delta = values[a] - values[b]
            groups = cluster([r["group"] for r in sub], delta)
            for k, col, ci in zip(metrics, delta.T, groups, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": a,
                        "baseline": b,
                        "metric": k,
                        "gain": int((col > 0).sum()),
                        "loss": int((col < 0).sum()),
                        **{
                            q: ci[q]
                            for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "paired_position_scores.csv": list(summary.values()),
        "paired_position_pairs.csv": pairs,
        "paired_position_gate.csv": [decision(summary)],
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full run required")
    out = root / model.STUDY / "grade"
    out.mkdir(exist_ok=True)
    base.check(out.parent / "execute", "all")
    stamp = {
        "code": digest(Path(__file__)),
        "prior": prior.DISCRETE,
        "gen": GEN,
        "refs": digest(refs),
        "parent": draw.protocol(paired),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
