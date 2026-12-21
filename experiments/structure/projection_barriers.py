"""Necessary stitch tests for the declared projection. No predictions are changed."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize
from minimum_seam_radius import individual
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import floor_error, min_chord

from experiments.structure import declared_projection as d
from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier
from sewable.gen.stitch_program import compact

base = d.base
STUDY = d.STUDY + "/barriers"
FULL = "0d5fb61a1eba845e5188537ed7346cb114cf226731e47226bf34b1237eabf435"
SPEC = Path("docs/projection-barriers.md")
KINDS = ("seam_equal", "ease", "gather")
CATEGORIES = ("free", "fixed", "closure", "coupled", "screen", "incomplete")
EPS = 1e-6


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": d.protocol(features, paired, refs),
        "receipt": FULL,
        "helpers": signature(
            ("minimum_seam_radius", "seam_reach", "free_boundary_lengths")
        ),
    }


def relaxed(edge, radius=10.0):
    if radius < 0:
        raise ValueError("Negative radius")
    delta = edge.pts[-1] - edge.pts[0]
    low = min_chord(delta, 2 * radius)
    if isinstance(edge, Line):
        return low, float(np.hypot(max(abs(delta)) + 2 * radius, min(abs(delta))))
    if isinstance(edge, Arc):
        return low, float("inf")
    if not isinstance(edge, (QuadBezier, CubicBezier)):
        raise TypeError("Unknown edge family")
    lo = edge.length() - radius * sum(max(abs(v)) for v in edge.length_grad())
    motion = ((radius, 0), (-radius, 0), (0, radius), (0, -radius))
    test = edge.copy()
    high = 0.0
    for moves in itertools.product(motion, repeat=len(edge.pts)):
        for v, pt, m in zip(test.pts, edge.pts, moves, strict=True):
            v[:] = pt + m
        high = max(high, test.length())
    return max(0.0, lo, low), high


def barriers(p, ops, outside):
    fixed = []
    free = []
    closure = []
    for j, op in enumerate(ops):
        edges = [p.edge(tuple(k)) for k in op[1:3]]
        first = floor_error(op, *(individual(e, 10.0)[1] for e in edges))
        if first <= 3 + EPS:
            continue
        fixed.append(j)
        second = floor_error(op, *(relaxed(e) for e in edges))
        if second > 3 + EPS:
            free.append(j)
    if not outside and fixed:
        raise ValueError("Isolated failure in passing screen")
    if outside and not fixed:
        for j, op in enumerate(ops):
            case = optimize(p, [op], turn=True, hard=True)
            if case is None or case["radius"] > 10.00001:
                closure.append(j)
    reason = (
        "screen"
        if not outside
        else "free"
        if free
        else "fixed"
        if fixed
        else "closure"
        if closure
        else "coupled"
    )
    return {"reason": reason, "fixed": fixed, "free": free, "closure": closure}


def rows(features, root, paired, refs, ids):
    src = d.s.sources(features, root, paired)
    archive = d.s.verify(root / d.STUDY, FULL)
    if read(archive[0] / "protocol.json") != d.protocol(features, paired, refs):
        raise ValueError("Projection drift")
    saved = d.s.verify(root / d.s.STUDY, d.g.DRAW)
    for i in ids:
        rec = checked(*archive, i)
        key = f"case_{i:03d}.json"
        head, entry, _, proof, _ = d.s.case(src, i)
        if (
            rec["input"][-1] != saved[1][key]
            or rec["head"] != head
            or checked(*saved, i)["input"] != proof
        ):
            raise ValueError("Wrong raw drawing")
        detail = rec["detail"]
        tag = rec["stratum"]
        if tag == "incomplete":
            yield {
                "rank": i,
                "input": archive[1][key],
                "stratum": tag,
                "reason": tag,
                "kinds": [],
            }
            continue
        ops = detail["ops"]
        outside = detail["radius"] is None or detail["radius"] > 10.00001
        if outside != (detail["reason"] == "outside"):
            raise ValueError("Different radius assignment")
        p = parse_output(compact(entry["drawing"]["geometry"]), "geometry")[0]
        z = barriers(p, ops, outside)
        yield {
            "rank": i,
            "input": archive[1][key],
            "stratum": tag,
            "kinds": [op[0] for op in ops],
            **z,
        }


def tables(result):
    summaries = []
    by_kind = []
    for scope, n in {
        "all": 500,
        "complete": 179,
        "correct": 92,
        "amount": 40,
        "role": 47,
    }.items():
        sub = [
            x
            for x in result
            if scope == "all"
            or (scope == "complete" and x["stratum"] != "incomplete")
            or scope == x["stratum"]
        ]
        if len(sub) != n:
            raise ValueError("Split drift")
        summaries.append(
            {
                "scope": scope,
                "n": n,
                **{k: sum(x["reason"] == k for x in sub) for k in CATEGORIES},
            }
        )
        for kind in ("all", *KINDS):
            rec = {"scope": scope, "kind": kind}
            for mode in ("total", "fixed", "free", "closure"):
                counts = [
                    sum(
                        kind == "all" or x["kinds"][j] == kind
                        for j in (
                            range(len(x["kinds"]))
                            if mode == "total"
                            else x.get(mode, [])
                        )
                    )
                    for x in sub
                ]
                rec[mode + "_designs"] = sum(c > 0 for c in counts)
                rec[mode + "_seams"] = sum(counts)
            by_kind.append(rec)
    return {"barrier_designs.csv": summaries, "barrier_seams.csv": by_kind}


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
        if i % 25 == 0:
            print(i, flush=True)
    if not any(r["stratum"] != "incomplete" for r in result):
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
