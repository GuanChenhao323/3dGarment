"""Locate correspondence losses and test necessary reach under signed sewing maps."""

import argparse
import json
from pathlib import Path

from audit_edge_assignment import classify
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from edge_assignment_gap import inspect
from marginal_draw import seal
from ordered_maps import alternatives, bounds
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from seam_reach import bound, locked
from stitch_topology import structure

from sewable.gen.stitch_program import compact

SOURCES = {
    "single_draft_grade": "grade_single_draft",
    "single_draft_projection": "single_draft_projection",
}
ARMS = ("program", "geometry")
SUBSETS = ("graph_gain", "match_loss", "verified_loss")


def subsets(a, b):
    return [
        k
        for k, flag in zip(
            SUBSETS,
            (
                not a["incidence"] and b["incidence"],
                a["complete"] and not b["complete"],
                a["verified"] and not b["verified"],
            ),
            strict=True,
        )
        if flag
    ]


def reach(p, source, target, labels):
    pins = locked(p)

    def possible(m):
        for a, b, _ in source[1]:
            if a not in m:
                continue
            kind, donor, value, _ = labels[tuple(sorted((m[a], m[b])))]
            if m[b] == donor:
                a, b = b, a
            if bound(p, [kind, a, b, value], pins) > 3.000001:
                return [False]
        return [True]

    return bounds(alternatives(source, target), possible)[0][0]


def inspect_cases(g, d, ref):
    result = {}
    old = g["scores"]["joint"]
    for k in ARMS:
        b = g["scores"][k]
        tags = subsets(old, b)
        if not tags:
            continue
        if not b["valid"] or not b["changed"] or d["owners"][k] not in d["entries"]:
            raise ValueError("Missing guided prediction")
        obj = d["entries"][d["owners"][k]]["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        gt, graph = reference(ref)
        detail = inspect(p, gt) if b["incidence"] and not b["complete"] else None
        where = classify(b, detail)
        eligible = int(b["oriented"] and not b["complete"])
        blocked = 0
        if eligible:
            target = structure(json.loads(ref["geometry_text"]))
            blocked = 1 - reach(p, structure(obj), target, expected(gt, graph))
        z = {
            x: int(x == where)
            for x in ("wrong", "panel", "edge", "tied", "limited", "complete")
        }
        z.update(
            {
                x: b[x]
                for x in (
                    "oriented",
                    "exact",
                    "verified",
                    "full_rule",
                    "self_pass",
                    "joint",
                    "t1_fail",
                    "t2",
                )
            }
        )
        z.update(
            eligible=eligible,
            blocked=blocked,
            complete_over=int(b["complete"] and b["over"] > 0),
            complete_cut=int(b["complete"] and b["t1_fail"]),
            complete_t2=int(b["complete"] and b["t2"]),
        )
        gap = None
        if detail is not None and not detail["limited"]:
            gap = [float(detail[x]) for x in ("panel_gap", "edge_gap")]
        result[k] = {"tags": tags, "counts": z, "gaps": gap}
    return result


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing rank")
    out = []
    for k in ARMS:
        for s in SUBSETS:
            a = [
                r["results"][k]["counts"]
                for r in rows
                if s in r["results"].get(k, {}).get("tags", [])
            ]
            n = {"program": (17, 6, 4), "geometry": (14, 4, 3)}[k][SUBSETS.index(s)]
            if len(a) != n:
                raise ValueError("Changed selection")
            out.append(
                {
                    "method": k,
                    "subset": s,
                    "n": n,
                    **{m: sum(x[m] for x in a) for m in a[0]},
                }
            )
    return {"single_draft_gaps.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    if not (
        h["single_draft_grade"]
        == "11601a56a55089c7aef6870a7924d3432cbd10b046384edb8ca531eb1358b5ec"
        and src["single_draft_grade"][0]["sources"]["single_draft_projection"]
        == h["single_draft_projection"]
        and src["single_draft_projection"][0]["paired"]
        == digest(paired / "paired.json")
        and inputs(root / "topology", "all", "grade_conditional_links")[0]["refs"]
        == digest(refs)
    ):
        raise ValueError("Different data")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": signature(
            (
                *SOURCES.values(),
                "audit_edge_assignment",
                "ordered_maps",
                "edge_assignment_gap",
                "seam_reach",
                "score_stitch_program",
                "marginal_draw",
            )
        ),
    }
    out = root / "single_draft_gaps"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed published tables")
        print("Verified assignment gaps")
        return
    targets = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        g, d = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if (
            g["input"]["single_draft_projection"] != sig["single_draft_projection"]
            or targets[i - 1]["design_id"] != d["design"]
        ):
            raise ValueError("Input drift")
        rows.append(
            {"rank": i, "input": sig, "results": inspect_cases(g, d, targets[i - 1])}
        )
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
