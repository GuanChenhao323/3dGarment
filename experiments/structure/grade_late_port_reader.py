"""Score visual programs inferred after fixing the untyped panel layout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_port_layouts as layout
from experiments.structure import late_port_reader as reader
from sewable.gen.stitch_program import compact

base = reader.base
g = layout.g
old = g.old
graphs = layout.graphs
STUDY = reader.model.STUDY + "/late_grade"
LABELS = "19a3440386833f5658850e51c58bfecfae1f6e937e23ce5f0d3a038223f1dc0f"
INPUT = "6f248c8a221f5bbcd4d60fdd2ff0a9056202cbd625f6d387dc27257472adedd7"
METHODS = ("plain", "typed", *reader.METHODS)
PAIRS = [
    ("typed", "local"),
    ("typed", "late"),
    ("late", "local"),
    ("late", "plain"),
    ("late", "shift"),
    ("typed", "repeat"),
]
METRICS = ("typed_graph", "directed_graph", "kind", "direction", "full", "common")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": reader.protocol(features, paired),
        "labels": layout.protocol(features, paired, refs),
        "predictions": INPUT,
        "prior": LABELS,
    }


def attach(plans, result, m):
    src = "typed" if m == "repeat" else "plain"
    plan = plans[src]
    codes = result["codes"][m]
    if len(codes) != len(plan["stitches"]):
        raise ValueError("Wrong code count")
    fallback = result["proof"].get(m, {}).get("status", 0)
    if m == "repeat" and fallback:
        raise ValueError("Missing optimum")
    return (
        {**plan, "operations": codes},
        src,
        {
            "changed": int(codes != plan["operations"]),
            "fallback": int(fallback != 0),
            "infeasible": int(fallback == 2),
        },
    )


def rows(features, root, paired, refs, ids):
    src = reader.drawing.sources(features, root, paired)
    pred = g.sp.verify(root / reader.STUDY, INPUT)
    prior = g.sp.verify(root / layout.STUDY, LABELS)
    if read(pred[0] / "protocol.json") != reader.protocol(features, paired) or read(
        prior[0] / "protocol.json"
    ) != layout.protocol(features, paired, refs):
        raise ValueError("Protocol drift")
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        plans = checked(*src, i)["plans"]
        p = checked(*pred, i)
        label = checked(*prior, i)
        if p["input"] != src[1][key] or label["input"][0] != p["input"]:
            raise ValueError("Wrong parent")
        ref = truth[i - 1]
        ground = annotated(
            old.structure(json.loads(ref["geometry_text"])),
            truth=old.expected(*old.reference(ref)),
        )
        target = (
            ground,
            graphs.network(graphs.s.bundles(ground)),
            rings(ground, True),
            rings(ground, False),
        )

        scores = {
            m: {**label["scores"][m], "changed": 0, "fallback": 0, "infeasible": 0}
            for m in ("plain", "typed")
        }
        for m in reader.METHODS:
            q, b, info = attach(plans, p, m)
            v = layout.score(q, target)
            if any(v[k] != scores[b][k] for k in ("graph", "positions", "ordered")):
                raise ValueError("Changed layout")
            scores[m] = {**v, **info}
        yield dict(
            rank=i,
            input=[x[1][key] for x in (src, pred, prior)],
            scores=scores,
            **{k: label[k] for k in ("novel", "unseen", "group")},
        )


def gate(scores, pairs):
    full = {(x["support"], x["method"]): x["full"] for x in scores}
    rows = []
    for b in ("local", "late"):
        net = full["all", "typed"] - full["all", b]
        unseen = full["unseen", "typed"] - full["unseen", b]
        (lo,) = [
            x["lo_ppm"]
            for x in pairs
            if (x["support"], x["method"], x["control"], x["metric"])
            == ("all", "typed", b, "full")
        ]
        rows.append(
            {
                "control": b,
                "net": net,
                "unseen": unseen,
                "lo_ppm": lo,
                "passes": int(net >= 5 and unseen >= 0 and lo > 0),
            }
        )
    return rows


def tables(result):
    scores = []
    pairs = []
    for tag, n in g.TAGS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Different denominator")
        for m in METHODS:
            v = [r["scores"][m] for r in rows]
            scores.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(x[k] for x in v) for k in v[0]},
                }
            )
        for m, b in PAIRS:
            delta = np.array(
                [[r["scores"][m][k] - r["scores"][b][k] for k in METRICS] for r in rows]
            )
            ci = cluster([r["group"] for r in rows], delta)
            for key, x, stats in zip(METRICS, delta.T, ci, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": m,
                        "control": b,
                        "metric": key,
                        "net": int(x.sum()),
                        "rise": int(sum(x > 0)),
                        "fall": int(sum(x < 0)),
                        **{
                            k: stats[k]
                            for k in (
                                "groups",
                                "positive",
                                "negative",
                                "lo_ppm",
                                "hi_ppm",
                                "delta_ppm",
                            )
                        },
                    }
                )
    return {
        "late_port_gate.csv": gate(scores, pairs),
        "late_port_layouts.csv": scores,
        "late_port_pairs.csv": pairs,
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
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
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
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
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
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
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
