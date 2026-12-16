"""Grade sealed conditional-link outputs on the original development split."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import ARMS, PILOT, private
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from score_prefix_beam import METRICS, compare
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

STRATA = {"all": 500, "unseen": 111, "new_order": 62, "prior": 388, "new_graph": 34}


def tally(plan, target, base):
    actions = plan.get("actions")
    graph = shape(actions) if actions else None
    z = compare(graph, target)
    if not graph:
        return dict(z, fewer=0, extra=0, changed=1, under=0, over=0)
    delta = len(graph[1]) - len(target[1])
    return dict(
        z,
        fewer=int(delta < 0),
        extra=int(delta > 0),
        under=max(0, -delta),
        over=max(0, delta),
        changed=int(actions != base),
    )


def tables(rows):
    scores = []
    pairs = []
    for tag in STRATA:
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        for k in ARMS:
            values = [r["results"][k] for r in g]
            totals = {f: sum(z[f] for z in values) for f in values[0]}
            scores.append(dict(support=tag, method=k, n=len(g), **totals))
        for a, b in (
            ("conditional", "joint"),
            ("conditional", "half"),
            ("half", "joint"),
        ):
            z = np.array(
                [[r["results"][a][f] - r["results"][b][f] for f in METRICS] for r in g]
            )
            for f, col, ci in zip(METRICS, z.T, interval(z), strict=True):
                pairs.append(effect(tag, a, b, f, col, ci))
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, archive, split, root, first):
    private(root)
    part = "first" if first else "all"
    sources = (root / "plans", archive / "grade", split)
    names = (
        "plan_conditional_links",
        "grade_boundary_bundles",
        "grade_geometry_controls",
    )
    meta, ff = zip(
        *(
            inputs(p, part if i == 0 else "all", s)
            for i, (p, s) in enumerate(zip(sources, names, strict=True))
        ),
        strict=True,
    )
    if (
        meta[0]["paired"] != digest(paired / "paired.json")
        or meta[0]["plan"] != digest(Path("docs/conditional-links.md"))
        or meta[1]["decoded"] != digest(archive / "blind/protocol.json")
        or not digest(refs) == meta[1]["refs"] == meta[2]["refs"]
    ):
        raise ValueError("Wrong reference inputs")
    out = root / "topology"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "compare_vertex_transfer",
                    "score_coupled_images",
                    "score_prefix_beam",
                    "score_anonymous_beam",
                    "audit_sewn_order",
                    "stitch_topology",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "draw_port_stream",
                    "direct_gather_mode",
                )
            ),
            "sources": [digest(d / "protocol.json") for d in sources],
            "refs": digest(refs),
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "grade_conditional_links")[1]
    truth = cohort(paired, refs)
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d = checked(sources[0], ff[0], i)
        b = checked(split, ff[2], i)
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        base = d["plans"]["joint"].get("actions")
        results = {k: tally(d["plans"][k], target, base) for k in ARMS}
        tags = ["all"]
        if b["unseen"]:
            tags.append("unseen")
        if b["novel"]:
            tags.append("new_order")
        if i > 112:
            prior = checked(sources[1], ff[1], i)
            if prior["input"] != d["input"] or prior["results"]["joint"] != {
                k: results["joint"][k] for k in METRICS
            }:
                raise ValueError("Prior score drift")
            tags.append("prior")
            if "new_graph" in prior["tags"]:
                tags.append("new_graph")
        row = {
            "source": h,
            "rank": i,
            "input": [f.get(name) for f in ff],
            "tags": tags,
            "results": results,
        }
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        rows.append(row)
        saved[name] = digest(out / name)
    if not first and any(
        sum(tag in r["tags"] for r in rows) != n for tag, n in STRATA.items()
    ):
        raise ValueError("Wrong support")
    finish(out, part, saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "archive", "split", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
