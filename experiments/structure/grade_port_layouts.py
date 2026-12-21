"""Score generated panel and stitch layouts without any reference-driven selection."""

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

from experiments.structure import check_visual_seam_votes as baseline
from experiments.structure import draw_port_panels as drawing
from experiments.structure import grade_contact_roles as graphs
from sewable.gen.stitch_program import compact

g = baseline.g
model = drawing.model
base = model.base
old = g.old
STUDY = model.STUDY + "/layout_grade"
FIELDS = (
    "rejected",
    "panel_count",
    "stitch_count",
    "both",
    "graph",
    "typed_graph",
    "directed_graph",
    *g.CYCLIC,
)
METHODS = (*model.ARMS, "coupled")
METRICS = FIELDS[1:]
PAIRS = [("typed", "plain"), ("typed", "coupled"), ("plain", "coupled")]


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": model.protocol(features, paired),
        "checker": g.protocol(features, paired, refs),
        "earlier": baseline.FULL,
        "graph": graphs.protocol(features, paired, refs),
        "adapter": digest(Path(drawing.__file__)),
    }


def layout(plan):
    return (
        {p: len(edges) for p, edges in plan["slots"].items()},
        [(tuple(a), tuple(b), flag) for a, b, flag in plan["stitches"]],
    )


def score(plan, target):
    if "failure" in plan:
        return {**dict.fromkeys(FIELDS, 0), "rejected": 1}
    raw = layout(plan)
    ground, network, ordered, complete = target
    size, links = ground
    names = len(raw[0]) == len(size)
    number = len(raw[1]) == len(links) // 2
    pred = graphs.network(graphs.s.bundles(annotated(raw, ops=plan["operations"])))
    z = g.cyclic(raw, plan["operations"], ordered, complete)
    a, b, c = [
        int(graphs.matches(pred, network, k)) for k in ("graph", "kind", "directed")
    ]
    if not z["direction"] <= c <= b <= a <= int(names and number):
        raise ValueError("Graph invariants")
    return {
        "rejected": 0,
        "panel_count": int(names),
        "stitch_count": int(number),
        "both": int(names and number),
        "graph": a,
        "typed_graph": b,
        "directed_graph": c,
        **z,
    }


def rows(features, root, paired, refs, ids):
    src = drawing.sources(features, root, paired)
    prior = g.sp.verify(root / g.STUDY, baseline.FULL)
    if read(prior[0] / "protocol.json") != g.protocol(features, paired, refs):
        raise ValueError("S42 drift")
    plans = g.sp.model.inputs(root, paired)
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        oldrow = checked(*prior, i)
        pred = checked(*src, i)["plans"]
        coupled = checked(*plans, i)["plans"]["coupled"]["partners"]
        raw = g.named(coupled)
        control = {
            "slots": {k: [0] * v for k, v in raw[0].items()},
            "stitches": raw[1],
            "operations": coupled["operations"],
        }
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
        scores = {m: score(v, target) for m, v in {**pred, "coupled": control}.items()}
        if any(
            scores["coupled"][k] != oldrow["scores"]["program"][k] for k in g.CYCLIC
        ):
            raise ValueError("Baseline drift")
        yield {
            "rank": i,
            "input": [v[1][key] for v in (src, prior, plans)],
            "scores": scores,
            **{k: oldrow[k] for k in ("novel", "unseen", "group")},
        }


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
        "port_layouts.csv": scores,
        "port_layout_pairs.csv": pairs,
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
