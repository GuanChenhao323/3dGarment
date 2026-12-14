"""Minimum number of gather values and cost of tying by generated panel incidence."""

import argparse
import itertools
import json
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

GROUPS = (
    "garment",
    "donor",
    "receiver",
    "pair",
    "bipartite",
    "connected",
    "independent",
)
PERMS = 128


def band(r, length):
    r = Fraction(str(r))
    length = Fraction(str(length))
    if not Fraction(11, 10) <= r <= 3 or length <= 0:
        raise ValueError("Unsupported request")
    d = 3 * r / length
    return max(Fraction(11, 10), r - d), min(Fraction(3), r + d)


def grid(v):
    import math

    return [(math.ceil(a * 100), math.floor(b * 100)) for a, b in v]


def minimum(v):
    if any(a > b for a, b in v):
        return None
    selected = []
    packing = []
    for i in sorted(range(len(v)), key=lambda j: v[j][1]):
        a, b = v[i]
        if not selected or a > selected[-1]:
            selected.append(b)
            packing.append(i)
    if any(not any(a <= x <= b for x in selected) for a, b in v) or any(
        v[i][1] >= v[j][0] for i, j in itertools.pairwise(packing)
    ):
        raise ValueError("Bound and construction disagree")
    return {"indices": packing, "values": [str(x) for x in selected]}


def grouping(edges, method):
    if method == "garment":
        return [0] * len(edges)
    if method == "independent":
        return list(range(len(edges)))
    if method == "donor":
        return [a for a, b in edges]
    if method == "receiver":
        return [b for a, b in edges]
    if method == "pair":
        return list(edges)
    if method not in ("bipartite", "connected"):
        raise ValueError(method)
    parent = {}

    def root(k):
        while parent.setdefault(k, k) != k:
            k = parent[k]
        return k

    for a, b in edges:
        u, v = root((0, a)), root((int(method == "bipartite"), b))
        if u != v:
            parent[v] = u
    return [root((0, a)) for a, b in edges]


def feasible(groups, intervals):
    common = {}
    for k, (a, b) in zip(groups, intervals, strict=True):
        x, y = common.get(k, (a, b))
        if max(a, x) > min(b, y):
            return False
        common[k] = (max(a, x), min(b, y))
    return True


def assess(samples, i):
    edges = [(x[0], x[1]) for x in samples]
    v = [band(x[2], x[3]) for x in samples]
    # Integer endpoint ranks preserve equality and all closed-interval intersections.
    ranks = {x: j for j, x in enumerate(sorted({k for z in v for k in z}))}
    compact_v = [(ranks[a], ranks[b]) for a, b in v]
    rng = random.Random(1212 + i)
    permutations = [rng.sample(compact_v, len(v)) for _ in range(PERMS)]
    integer = grid(v)
    optimum = minimum(v)
    discrete = minimum(integer)
    k = len(optimum["indices"])
    views = {}
    for m in GROUPS:
        labels = grouping(edges, m)
        size = len(set(labels))
        ok = feasible(labels, compact_v)
        cents = feasible(labels, integer)
        if (ok and size < k) or (
            cents and (not ok or discrete is None or size < len(discrete["indices"]))
        ):
            raise ValueError("Impossible grouping")
        shuffled = (
            PERMS * int(ok)
            if size in (0, 1, len(v)) or k <= 1
            else sum(feasible(labels, x) for x in permutations)
        )
        views[m] = {
            "groups": size,
            "possible": int(ok),
            "on_grid": int(cents),
            "permuted": shuffled,
        }
    return {"n": len(v), "minimum": optimum, "grid": discrete, "methods": views}


def inspect(ref, d, g, i):
    gt = expected(*reference(ref))
    all_ = [
        (a[0], next(x[0] for x in key if x != a), r, length)
        for key, (kind, a, r, length) in gt.items()
        if kind == "gather"
    ]
    e = d["entry"]
    visible = []
    if e["status"] == "ok":
        m = e["owners"]["learned"]
        obj = e["drafts"][m]["geometry"]
        trace = g["proof"][m]["initial"]["correspondence"]
        ops = expand(obj, e["rules"]["learned"])
        targets = score(gt, obj["stitches"], ops, trace)
        by_address = {pair(*op[1:3]): op for op in ops}
        for seam, link in zip(obj["stitches"], trace, strict=True):
            if link["source"] != "gt_match":
                continue
            a, b = seam[:2]
            op = by_address[pair(a, b)]
            u, w = link["gt"]
            kind, donor, r, length = gt[pair(u, w)]
            if kind != "gather" or op[0] != "gather":
                continue
            if tuple(op[1]) != tuple(a if tuple(u) == donor else b):
                continue
            visible.append((op[1][0], op[2][0], r, length))
        if len(visible) != targets["gather"]["side"]:
            raise ValueError("Changed donor selection")
    return {"reference": assess(all_, i), "matched": assess(visible, i)}


def tables(rows):
    scores = []
    sizes = []
    for stage in ("reference", "matched"):
        for tag in ("all", "seen", "unseen", "other", "multi"):
            seq = [
                r[stage]
                for r in rows
                if tag in ("all", r["support"], r["gathers"])
                or (tag == "multi" and len(r[stage]["minimum"]["indices"]) > 1)
            ]
            if not seq:
                continue
            active = [r for r in seq if r["n"]]
            hist = Counter(len(r["minimum"]["indices"]) for r in seq)
            base = {
                "support": tag,
                "stage": stage,
                "n": len(seq),
                "active": len(active),
                "seams": sum(r["n"] for r in seq),
            }
            sizes.append(
                dict(
                    **base,
                    zero=hist[0],
                    one=hist[1],
                    two=hist[2],
                    three=hist[3],
                    four_plus=sum(x for j, x in hist.items() if j >= 4),
                    necessary=sum(j * x for j, x in hist.items()),
                    grid_impossible=sum(r["grid"] is None for r in seq),
                    grid_more=sum(
                        r["grid"] is not None
                        and len(r["grid"]["indices"]) > len(r["minimum"]["indices"])
                        for r in seq
                    ),
                )
            )
            for m in GROUPS:
                z = [r["methods"][m] for r in active]
                scores.append(
                    dict(
                        **base,
                        method=m,
                        permutations=PERMS,
                        **{
                            k: sum(r[k] for r in z)
                            for k in ("groups", "possible", "on_grid", "permuted")
                        },
                    )
                )
    return {"scores.csv": scores, "strata.csv": sizes}


def run(paired, refs, draw, grade, out, first):
    dm, df = inputs(draw, "all", "draw_role_amount")
    gm, gf = inputs(grade, "all", "grade_role_amount")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and gm["refs"] == digest(refs)
        and dm["paired"] == digest(paired / "paired.json")
        and gm["source"] == digest(draw / "all/done.json")
    ):
        raise ValueError("Different study")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_coupled_images",
                    "draw_port_stream",
                )
            ),
            "grade": digest(grade / "all/done.json"),
            "refs": gm["refs"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "gather_parameter_groups")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            row = checked(out, pilot, i)
        else:
            d, g = checked(draw, df, i), checked(grade, gf, i)
            if g["design"] != ref["design_id"] or g["input"] != df[name]:
                raise ValueError("Wrong source")
            row = dict(
                rank=i,
                source=stamp,
                support=g["support"],
                gathers=g["gathers"],
                **inspect(ref, d, g, i),
            )
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
