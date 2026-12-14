"""Bound directed errors over every exact oriented seam graph correspondence."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from intervene_contact_amount import pattern
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

ARMS = ("equal", "learned", "table")


def components(graph):
    sizes, seams = graph
    mate = {}
    for a, b, f in seams:
        if a == b or a in mate or b in mate:
            raise ValueError("Nonunique mate")
        mate[a] = (b, int(f))
        mate[b] = (a, int(f))

    def rooted(v):
        index = {v: 0}
        order = [v]
        code = []
        for u in order:
            p, i = u
            successor = (p, (i + 1) % sizes[p])
            w, flip = mate.get(u, (None, -1))
            for t in (successor, w):
                if t is not None and t not in index:
                    index[t] = len(order)
                    order.append(t)
            code.append((index[successor], index.get(w, -1), flip))
        return tuple(code), order

    unseen = {(p, i) for p, n in sizes.items() for i in range(n)}
    result = []
    while unseen:
        code, vs = rooted(min(unseen))
        unseen.difference_update(vs)
        result.append((code, vs))
    return result, rooted


def alignments(src, ref):
    """A root image forces the successor and mate transitions of its component."""
    left, _ = components(src)
    right, rooted = components(ref)
    if len(left) != len(right):
        raise ValueError("Different component count")
    by_component = {}
    for i, (code, order) in enumerate(left):
        for j, (_, vertices) in enumerate(right):
            if len(vertices) != len(order):
                continue
            for v in vertices:
                alt, w = rooted(v)
                if alt == code:
                    by_component.setdefault((i, j), []).append(
                        dict(zip(order, w, strict=True))
                    )
    return len(left), by_component


def bound(n, values, maximum=False):
    cost = np.full((n, n), np.inf)
    for key, vs in values.items():
        cost[key] = -max(vs) if maximum else min(vs)
    a, b = linear_sum_assignment(cost)
    return abs(int(cost[a, b].sum()))


def instruction(truth, a, b, ga, gb):
    c = truth.seam_relation_for_stitch(ga, gb)
    if c is None or pair(c.args["a"], c.args["b"]) != pair(ga, gb):
        raise ValueError("Missing declaration")
    if c.type == "seam_equal":
        return c.type, a, b
    if c.type not in ("gather", "ease"):
        raise ValueError("Unsupported relation")
    if tuple(c.args["a"]) == gb:
        a, b = b, a
    return c.type, a, b, c.args["r" if c.type == "gather" else "r_max"]


def programs(src, gt, truth):
    n, maps = alignments(src, gt)
    plans = {}
    addresses = {pair(a, b): set() for a, b, _ in src[1]}
    rules = {k: set() for k in addresses}
    for key, variants in maps.items():
        plans[key] = []
        for m in variants:
            ops = []
            for (a, b), images in addresses.items():
                if a not in m:
                    continue
                op = instruction(truth, a, b, m[a], m[b])
                ops.append(op)
                images.add(pair(m[a], m[b]))
                rules[a, b].add(op)
            plans[key].append(ops)
    # Component isomorphism is an equivalence relation. Each candidate component
    # pairing extends to a full bijection when global multiplicities agree.
    totals = {k: [len(z) for z in vs] for k, vs in plans.items()}
    if bound(n, totals) != len(addresses) or any(not v for v in rules.values()):
        raise ValueError("Incomplete structural assignment")
    return n, plans, addresses, rules


def score(q, n, plans):
    sums = {}
    for key, variants in plans.items():
        sums[key] = [sum(residual(q, t) > 3 for t in ops) for ops in variants]
    lo = bound(n, sums)
    hi = bound(n, sums, True)
    cut = int(bool(failures(q)))
    return {
        "min_errors": lo,
        "max_errors": hi,
        "cut": cut,
        "possible": int(not cut and not lo),
        "robust": int(not cut and not hi),
        "directed": int(not hi),
        "varies": int(hi != lo),
    }


def assess(d, g, ref):
    e = d["entry"]
    src = structure(e["drafts"][e["owners"]["learned"]]["geometry"])
    gt = structure(json.loads(ref["geometry_text"]))
    if not src[1] or contour_key(*src) != contour_key(*gt):
        raise ValueError("Wrong signed structure")
    _, truth = reference(ref)
    n, plans, addresses, rules = programs(src, gt, truth)
    scores = {}
    for arm in ARMS:
        owner = e["owners"][arm]
        draft = e["drafts"][owner]
        if structure(draft["geometry"]) != src or e["steps"][owner]["status"] != "ok":
            raise ValueError("Different plans or missing solution")
        q = restore(pattern(draft), **e["steps"][owner]["step"])
        v = score(q, n, plans)
        baseline = g["scores"][arm]
        if v["cut"] != baseline["t1_fail"]:
            raise ValueError("Cut status drift")
        v.update(
            verified=baseline["verified"],
            both=v["robust"] * baseline["verified"],
            t2=baseline["t2"],
        )
        scores[arm] = v
    return {
        "scores": scores,
        "seams": len(src[1]),
        "multiple": sum(len(v) > 1 for v in addresses.values()),
        "ambiguous": sum(len(v) > 1 for v in rules.values()),
        "role_ambiguous": sum(len({op[:3] for op in v}) > 1 for v in rules.values()),
        "complete": g["scores"]["learned"]["complete"],
        "gathers": g["gathers"],
    }


def tables(rows):
    pool = [r for r in rows if r["signed"]]
    result = []
    for tag, seq in (
        ("all", rows),
        ("exact", pool),
        ("complete", [r for r in pool if r["complete"]]),
        ("incomplete", [r for r in pool if not r["complete"]]),
        ("other", [r for r in pool if r["gathers"] == "other"]),
        ("unique", [r for r in pool if not r["ambiguous"]]),
        ("ambiguous", [r for r in pool if r["ambiguous"]]),
    ):
        sub = [r for r in seq if r["signed"]]
        if not sub:
            continue
        for arm in ARMS:
            results = [r["scores"][arm] for r in sub]
            result.append(
                dict(
                    support=tag,
                    n=len(seq),
                    signed=len(sub),
                    method=arm,
                    **{
                        k: sum(r[k] for r in sub)
                        for k in ("seams", "multiple", "ambiguous", "role_ambiguous")
                    },
                    **{k: sum(r[k] for r in results) for k in results[0]},
                    **{
                        k + "_" + m: sum(
                            (r["scores"][arm]["robust"] - r["scores"][m]["robust"]) == z
                            for r in sub
                        )
                        for m in ARMS
                        for k, z in (("gain", 1), ("loss", -1))
                    },
                )
            )
    return {"orbits.csv": result}


def run(paired, refs, draw, graded, out, first):
    roots = (draw, graded)
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Changed archive")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["source"] != digest(draw / "all/done.json")
        or meta[1]["refs"] != digest(refs)
    ):
        raise ValueError("Different cohort")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "sources": [digest(d / "all/done.json") for d in roots],
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "stitch_topology",
                    "score_stitch_program",
                    "repair_rectangular_panels",
                    "grade_role_amount",
                    "intervene_contact_amount",
                    "free_boundary_lengths",
                    "guard_cut_geometry",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    files = {}
    rows = []
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        name = f"case_{i:03d}.json"
        d, g = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        inputs = [s["files"][name] for s in src]
        if g["input"] != inputs[0] or g["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Wrong design")
        if not first and i <= SIZE + 8:
            row = checked(out, pilot["files"], i)
            if row["inputs"] != inputs:
                raise ValueError("Pilot inputs")
        else:
            row = {
                "rank": i,
                "design": g["design"],
                "source": stamp,
                "inputs": inputs,
                "signed": g["signed"],
            }
            if row["signed"]:
                row.update(assess(d, g, cases[i - 1]))
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "graded", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
