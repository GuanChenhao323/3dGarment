"""Test scalar support under a single coherent garment correspondence."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, quality, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_contour_amounts import addresses, load_fit
from paired8_transfer import load_sources
from paired_program_peers import archive
from predict_cycle_options import FIT, PLAN, READERS, key_for
from predict_stitch_program import digest
from scipy.optimize import linear_sum_assignment
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

PRED = "15aadd62672cff4d696921f8fc9d4c8e7d3e16285ac97f19eaa66969c591f5cf"
OLD = "464bc6a2d8f8778b26eeae5a0c085ba4211bcfb235ebb5fae95feae307d02d70"
NAMES = ("order", "kind", "donor", "global", "address", "four", "chosen")


def nearest(values, target):
    j = np.searchsorted(values, target)
    return min(values[max(0, j - 1) : j + 1], key=lambda v: abs(v - target))


def level(p, q):
    if p[0] != q[0]:
        return 1
    if p[0] == "seam_equal":
        return 7
    if p[1] != q[1]:
        return 2
    menu, pool, all_values = p[2]

    def hit(v):
        return quality((p[0], p[1], v, None), q) == 4

    if hit(menu[0]):
        return 7
    if any(hit(v) for v in menu[1:]):
        return 6
    if hit(nearest(pool, q[2])):
        return 5
    return 3 + int(hit(nearest(all_values, q[2])))


def rooted(a, b, u, v):
    seen = {}
    used = set()
    stack = [(u, v)]
    z = 7
    while stack:
        x, y = stack.pop()
        if x in seen:
            if seen[x] != y:
                return 0
            continue
        if y in used or a[x][2] != b[y][2]:
            return 0
        seen[x] = y
        used.add(y)
        stack.append((a[x][0], b[y][0]))
        if a[x][1] is not None:
            z = min(z, level(a[x][3], b[y][3]))
            stack.append((a[x][1], b[y][1]))
    if len(seen) != len(a) or len(used) != len(b):
        raise ValueError("Incomplete matching")
    return z


def compare(a, b):
    if len(a) != len(b):
        return 0
    scores = np.zeros((len(a), len(b)), int)
    for i, r in enumerate(a):
        hist = Counter(t[2] for t in r.values())
        u = min(r, key=lambda x: hist[r[x][2]])
        for j, s in enumerate(b):
            if len(r) == len(s) and Counter(t[2] for t in s.values()) == hist:
                scores[i, j] = max(rooted(r, s, u, v) for v in s if s[v][2] == r[u][2])
    for k in range(7, 0, -1):
        penalty = (scores < k).astype(int)
        if not penalty[linear_sum_assignment(penalty)].any():
            return k
    return 0


def evaluate(g, options, goal, old, bank, cache):
    def values(key):
        if key not in cache:
            cache[key] = np.unique([u[0] for u in bank.groups[key]])
        return cache[key]

    codes = []
    for op, spec in zip(options, addresses(g), strict=True):
        if op == 0:
            codes.append(0)
        else:
            kind, side, menu = op
            local = values(key_for(bank, spec, kind, side))
            if not all(v in local for v in menu):
                raise ValueError("Out-of-pool option")
            codes.append([kind, side, (menu, local, values((3, "", kind)))])
    z = compare(rings(annotated(structure(g), ops=codes), True), goal)
    for k, f in [(1, "order"), (2, "kind"), (3, "donor"), (7, "full")]:
        if (z >= k) != old["sewn_" + f]:
            raise ValueError("Inconsistent replay")
    return z


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Wrong cohort")
    out = []
    for s in ("all", "nonmodal", "other"):
        subset = [r for r in rows if s == "all" or r["nonmodal"] == (s == "nonmodal")]
        if len(subset) != {"all": 500, "nonmodal": 303, "other": 197}[s]:
            raise ValueError("Subset drift")
        for flag in ("all", "no_order", "both", "shape", "procedure", "neither"):
            g = [r for r in subset if flag == "all" or r["group"] == flag]
            for m in READERS:
                out.append(
                    {
                        "subset": s,
                        "group": flag,
                        "reader": m,
                        "n": len(g),
                        **{
                            f: sum(r[m] >= k for r in g) for k, f in enumerate(NAMES, 1)
                        },
                    }
                )
    return {"option_support.csv": out}


def run(val, adr, refs, amounts, root, first, published):
    hashes, _, _, _, texts, truth = load_sources(val, adr, refs)
    src = root / "cycle_options"
    prev = root / "cross_scores"
    out = root / "option_scores"
    m, pf = inputs(src, "all", "predict_cycle_options")
    history, of = inputs(prev, "all", "grade_cycle_amounts")
    if (
        digest(src / "all/done.json") != PRED
        or digest(prev / "all/done.json") != OLD
        or digest(PLAN) != m["plan"]
        or digest(refs) != history["refs"]
        or digest(amounts / "fit/all/done.json") != FIT
    ):
        raise ValueError("Wrong inputs")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "pred": PRED,
        "prev": OLD,
        "refs": digest(refs),
        "bank": FIT,
        "drawings": hashes,
        "helpers": {
            **history["helpers"],
            **signature(
                ("predict_cycle_options", "grade_cycle_amounts", "fit_contour_amounts")
            ),
        },
    }

    def sig(name):
        return [pf[name], of[name]]

    if published:
        record, index = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, index, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Archive mismatch")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced amount support")
        return

    bank = load_fit(amounts)
    cache = {}

    def one(i, name):
        p = checked(src, pf, i)
        h = checked(prev, of, i)
        r = truth[i - 1]
        if r["design_id"] != p["design"] or p["input"] != h["input"][0]:
            raise ValueError("Wrong order")
        labels = expected(*reference(r))
        nonmodal = any(
            k == "gather" and abs(v - 1.1) > 1e-6 for k, _, v, _ in labels.values()
        )
        goal = rings(
            annotated(structure(json.loads(r["geometry_text"])), truth=labels), True
        )
        vals = {}
        for m in READERS:
            prior = h["scores"]["geometry"][m + "_contour"]
            if prior["valid"] != (p["options"] is not None):
                raise ValueError("Changed rejection")
            vals[m] = (
                evaluate(
                    json.loads(texts["geometry"][i - 1]),
                    p["options"][m],
                    goal,
                    prior,
                    bank,
                    cache,
                )
                if prior["valid"]
                else 0
            )
        good = [m for m in READERS if vals[m] >= 3]
        group = (
            "no_order"
            if not vals["shape"]
            else "both"
            if len(good) == 2
            else good[0]
            if good
            else "neither"
        )
        return {"input": sig(name), "nonmodal": nonmodal, "group": group, **vals}

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "amounts", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
