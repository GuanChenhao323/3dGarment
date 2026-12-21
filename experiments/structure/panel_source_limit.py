"""Reference-only necessary conditions for recovering a full list by changing coordinates."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, quality
from check_plan_evidence import render
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import read
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_stitch_program import parse_output

from experiments.structure import check_panel_sources as audit
from sewable.eval.metrics import match_edges
from sewable.gen.stitch_program import compact

g = audit.g
old = g.grade.old


def perfect(left, right, allows):
    if len(left) != len(right):
        return False
    if not left:
        return True
    penalty = np.array([[int(not allows(x, y)) for y in right] for x in left])
    return not penalty[linear_sum_assignment(penalty)].any()


def incident(links):
    out = defaultdict(dict)
    for (panel, idx), (_, _, op) in links.items():
        out[panel][idx] = op
    return out


def compatible(x, y):
    return quality(x, y) == 4


def unordered(p, t):
    def fits(x, y):
        return perfect(list(x.values()), list(y.values()), compatible)

    return perfect(list(p.values()), list(t.values()), fits)


def fixed_sources(pred, target, entries, gt):
    # Each chosen panel is matched to an arbitrary target. Ignore adjacent choices.
    patterns = [
        parse_output(compact(e["drawing"]["geometry"]), "geometry")[0] for e in entries
    ]

    def fits(a, b):
        p, t = pred[a], target[b]
        if len(p) != len(t) or not perfect(
            list(p.values()), list(t.values()), compatible
        ):
            return False
        for pattern in patterns:
            mapping = match_edges(pattern.panels[a], gt.panels[b])
            if all(
                mapping.get(i) in t and compatible(op, t[mapping[i]])
                for i, op in p.items()
            ):
                return True
        return False

    return perfect(list(pred), list(target), fits)


def run(root, paired, refs, published):
    private(root)
    grades = g.earlier.grade.old.verify(root / g.STUDY, audit.FULL)
    if read(grades[0] / "protocol.json") != g.protocol(paired, refs):
        raise ValueError("Wrong grades")
    pred = g.earlier.grade.old.verify(root / g.model.STUDY, g.DRAW)
    src = g.model.sources(root, paired)
    rows = []
    for i, ref in enumerate(cohort(paired, refs), 1):
        v = checked(*grades, i)
        saved = checked(*pred, i)
        entries, _, files = g.model.case(src, i)
        if saved["input"] != files or v["input"] != pred[1][f"case_{i:03d}.json"]:
            raise ValueError("Broken evidence")
        obj = entries[0]["drawing"]["geometry"]
        p = incident(
            annotated(old.structure(obj), ops=entries[0]["rules"]["program"])[1]
        )
        gt, graph = old.reference(ref)
        t = incident(
            annotated(
                old.structure(json.loads(ref["geometry_text"])),
                truth=old.expected(gt, graph),
            )[1]
        )
        a = v["scores"]["whole_program"]["program"]
        b = v["scores"]["mix_program"]["program"]
        search = v["outcome"]["program"]
        free = unordered(p, t)
        pair = free and fixed_sources(p, t, entries, gt)
        if not max(a["full_rule"], b["full_rule"]) <= pair <= free:
            raise ValueError("Counterexample to necessary condition")
        rows.append(
            {
                "search": search["reason"],
                "truncated": search["truncated"],
                "unseen": v["unseen"],
                "novel": v["novel"],
                "whole": a["full_rule"],
                "mix": b["full_rule"],
                "joint": b["joint"],
                "arbitrary": int(free),
                "sources": int(pair),
            }
        )
    out = []
    for scope in (
        "all",
        "already",
        "accepted",
        "none",
        "exhausted",
        "truncated",
        "unseen",
        "novel",
    ):
        sub = [
            r
            for r in rows
            if scope == "all" or r["search"] == scope or r.get(scope) == 1
        ]
        out.append(
            {
                "scope": scope,
                "n": len(sub),
                **{
                    k: sum(r[k] for r in sub)
                    for k in ("whole", "mix", "joint", "arbitrary", "sources")
                },
            }
        )
    blob = render(out)
    if published and blob != Path("reports/panel_source_limit.csv").read_bytes():
        raise ValueError("Table drift")
    print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
