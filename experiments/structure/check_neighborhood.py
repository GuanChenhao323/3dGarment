"""Audit S74–75 and independently verify score intervals by enumerating line crossings."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import networkx as nx
import torch
from check_plan_evidence import render
from draw_port_stream import checked
from plan_conditional_links import private
from score_coupled_images import cohort

from experiments.structure import grade_port_prevalence as grade
from experiments.structure import port_recombine as graphs
from experiments.structure.certify_port_graphs import graph as neighbors
from experiments.structure.check_port_studies import verify

END = "317d129ca1ec2c373967feff019fe73887710481f92b2f006e13d0aea091d23e"
FILE = Path("reports/port_prevalence_check.csv")


def witness(y, p, t):
    # d0 and d1 are the target margins at the two endpoints.
    margins = {(y[t] - s, y[t] - s - p[t] + m) for s, m in zip(y, p, strict=True)}
    if any(max(a, b) < 0 for a, b in margins):
        return None, "dominated"
    points = {Fraction(0), Fraction(1)}
    for a, b in margins:
        if a * b < 0:
            points.add(Fraction(abs(a), abs(a) + abs(b)))
    allowed = []
    for x in points:
        u, v = x.denominator - x.numerator, x.numerator
        if min(a * u + b * v for a, b in margins) >= 0:
            allowed.append(x)
    if not allowed:
        return None, "combined"
    return [
        [x.numerator, x.denominator] for x in (min(allowed), max(allowed))
    ], "possible"


def run(features, root, paired, refs, published):
    private(root)
    torch.set_num_threads(1)
    modules = [
        (grade.src.src, grade.src.PRED),
        (grade.prev, grade.PRIOR),
        (grade.src, grade.PRED),
        (grade, END),
    ]
    for m, h in modules:
        verify(m, h, features, root, paired, refs)
    inputs = [grade.g.sp.verify(root / m.STUDY, h) for m, h in modules]
    truth = cohort(paired, refs)
    outcomes = []
    for i in range(1, 501):
        a, b, c, d = [checked(*v, i) for v in inputs]
        key = f"case_{i:03d}.json"
        hashes = [v[1][key] for v in inputs]
        if (
            b["input"][0] != hashes[0]
            or c["input"] != hashes[0]
            or d["input"] != [hashes[2], hashes[1]]
        ):
            raise ValueError("Crossed records")
        raw = grade.prev.selected.old.structure(
            json.loads(truth[i - 1]["geometry_text"])
        )
        ref = graphs.graph(graphs.reference(raw))
        items = a["items"]
        hits = [
            int(nx.is_isomorphic(ref, graphs.graph(dict(neighbors(item["plan"])))))
            for item in items
        ]
        y = [v["scores"]["neighborhood"] for v in items]
        r, k = witness(y, c["priors"], hits.index(1)) if any(hits) else (None, "absent")
        if (
            r != d["interval"]
            or max(hits) != d["counts"]["available"]
            or int(r is not None) != d["counts"]["possible"]
        ):
            raise ValueError("Inconsistent independent support")
        for name, j in c["picked"].items():
            if d["scores"][name]["graph"] != hits[j]:
                raise ValueError("Wrong selected graph")
        outcomes.append({**{t: d[t] for t in ("novel", "unseen")}, "reason": k})
    out = []
    for tag, n in grade.g.TAGS.items():
        group = [r["reason"] for r in outcomes if tag == "all" or r[tag]]
        if len(group) != n:
            raise ValueError("Cohort drift")
        out.append(
            {
                "support": tag,
                "n": n,
                **{
                    k: group.count(k)
                    for k in ("absent", "dominated", "combined", "possible")
                },
            }
        )
    data = render(out)
    if published and data != FILE.read_bytes():
        raise ValueError("Changed report")
    print(data.decode("ascii"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
