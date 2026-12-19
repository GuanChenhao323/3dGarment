"""Separate empirical support from selection on the fixed Program drawings."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_contour_amounts import addresses, groups, load_fit
from grade_contour_amounts import LOCK
from grade_peer_fields import PREVIOUS
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations
from predict_stitch_program import digest
from program_peer_tables import conflict
from project_contour_amounts import FIT, READERS, ROLES
from project_stitch_addresses import answers
from score_rule_recovery import agreement
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

PROTOCOL = Path("docs/contour-amount-support.md")
WIDTHS = (1, 2, 4)
POLICIES = ("role", "support", *(m + str(k) for m in READERS for k in WIDTHS))


def proposals(pool, d, r, weighted):
    log = np.zeros(len(pool.d))
    if weighted:
        log = -0.5 * (
            ((pool.d - d) / (10 + 0.03 * d)) ** 2
            + ((pool.r - r) / (10 + 0.03 * r)) ** 2
        )
    live = np.ones(len(log), dtype=bool)
    values = []
    for _ in range(max(WIDTHS)):
        if not live.any():
            break
        w = np.zeros_like(log)
        w[live] = np.exp(log[live] - log[live].max())
        v = pool.best(w)
        i = np.searchsorted(pool.values, v)
        use = (pool.left <= i) & (i < pool.right)
        if not np.any(use & live) or v in values:
            raise ValueError("No gain")
        live &= ~use
        values.append(v)
    return values


def obtainable(v, req):
    kind, _, t, r = req
    return abs(v - t) * r / (t + int(kind == "ease")) <= 3


def analyze(bank, obj, p, ops, offers, req):
    flags = dict.fromkeys(POLICIES, True)
    locations = {
        pair(a, b): (tuple(a), spec)
        for (a, b, _), spec in zip(obj["stitches"], addresses(obj), strict=True)
    }
    for j, op in enumerate(ops):
        kind, a, b = op[:3]
        site = pair(a, b)
        start, spec = locations.pop(site)
        target = req[compact(site)]
        k, donor, t, r = target
        hits = agreement(k, t, r, op, tuple(donor) if donor else None)
        if not hits.get("side"):
            flags = dict.fromkeys(POLICIES, False)
        if kind == "seam_equal":
            continue
        side = int(start != tuple(a))
        lengths = [p.edge(tuple(edge)).length() for edge in (a, b)]
        bank.select(spec, kind, side, *lengths)
        group = next(g for g in groups(spec, kind, side) if g in bank.groups)
        pool = bank.cache[group]
        if hits.get("side"):
            flags["support"] &= any(obtainable(v, target) for v in pool.values)
        for m in READERS:
            menu = proposals(pool, *lengths, m == "contour")
            if offers[m][j] != [kind, a, b, menu[0]]:
                raise ValueError("Different top prediction")
            if hits.get("side"):
                for w in WIDTHS:
                    flags[m + str(w)] &= any(obtainable(v, target) for v in menu[:w])
    if locations:
        raise ValueError("Absent operation")
    return {k: int(v) for k, v in flags.items()}


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Expected full cohort")
    complete = [r for r in rows if r["requests"]]
    g = defaultdict(list)
    for r in complete:
        g[r["key"]].append(r)
    pairs = []
    for group in g.values():
        for a, b in combinations(group, 2):
            if any(conflict(u, b["requests"][k]) for k, u in a["requests"].items()):
                pairs.append((a, b))
    selected = [p for p in pairs if all(r["flags"]["emitted"]["role"] for r in p)]
    if (len(complete), len(pairs), len(selected)) != (126, 185, 41):
        raise ValueError("Different groups")
    result = []
    for role in ROLES:
        for k in POLICIES:
            hits = {r["rank"] for r in complete if r["flags"][role][k]}
            counts = {}
            for tag, pool in (("all", pairs), ("roles", selected)):
                wins = [p for p in pool if all(r["rank"] in hits for r in p)]
                counts[tag + "_pairs"] = len(wins)
                counts[tag + "_designs"] = len({r["rank"] for p in wins for r in p})
            result.append(
                dict(
                    source=role,
                    menu=k,
                    n=len(rows),
                    complete=len(complete),
                    full=len(hits),
                    **counts,
                )
            )
    return {"carc_support.csv": result}


def run(val, draw, peers, root, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    prior = peers / "grade"
    plans = root / "plans"
    _, pf = inputs(prior, "all", "grade_program_peers")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    _, idx = inputs(plans, "all", "project_contour_amounts")
    if (
        digest(prior / "all/done.json") != PREVIOUS
        or digest(draw / "all/done.json") != DRAW
        or digest(root / "fit/all/done.json") != FIT
        or digest(plans / "all/done.json") != LOCK
    ):
        raise ValueError("Different archive")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PROTOCOL),
        "helpers": signature(
            (
                "project_contour_amounts",
                "fit_contour_amounts",
                "grade_program_peers",
                "paired_program_peers",
                "score_rule_recovery",
                "program_peer_tables",
                "project_stitch_addresses",
                "grade_contour_amounts",
            )
        ),
        "previous": PREVIOUS,
        "fit": FIT,
        "draw": DRAW,
        "predictions": LOCK,
    }
    out = root / "support"
    if published:
        meta, f = inputs(out, "all", Path(__file__).stem)
        _, gf = inputs(root / "grade", "all", "grade_contour_amounts")
        rows = []
        for i in range(1, 501):
            a = checked(out, f, i)
            b = checked(root / "grade", gf, i)
            if (
                a["requests"] != b["requests"]
                or a["key"] != b["key"]
                or b["input"][-1] != a["input"][-1]
            ):
                raise ValueError("Different comparison")
            for role in ROLES:
                for m in READERS:
                    if (
                        a["flags"].get(role, {}).get(m + "1", 0)
                        != b["scores"][role + "_" + m]["full_rule"]
                    ):
                        raise ValueError("Single proposal differs")
            rows.append(a)
        if meta != stamp or any(
            render(v) != path.read_bytes()
            for k, v in tables(rows).items()
            for path in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different table")
        print("Support verified against independent scores")
        return
    bank = load_fit(root)
    cases, texts, _ = answers(val.parent / "paired", val, False)

    def evaluate(i, name):
        d = checked(draw, df, i)
        pred = checked(plans, idx, i)
        old = checked(prior, pf, i)
        if (
            d["design"] != cases[i - 1]["design_id"]
            or pred["key"] != old["key"]
            or not pred["input"] == df[name] == old["input"][0]
        ):
            raise ValueError("Different plans")
        req = old["requests"]
        flags = {}
        if req:
            text = texts["program"][i - 1]
            p = parse_output(text, "program")[0]
            item = d["drawings"]["program"]
            for role in ROLES:
                offered = {}
                for m in READERS:
                    name0 = pred["owners"][role + "_" + m]
                    offered[m] = (
                        pred["solutions"][name0]["operations"]
                        if name0 in pred["solutions"]
                        else operations(item, name0)
                    )
                flags[role] = analyze(
                    bank, json.loads(text), p, operations(item, role), offered, req
                )
                if flags[role]["role"] != int(old["scores"][role]["side"] == len(req)):
                    raise ValueError("Different direction test")
        return {
            "input": [df[name], pf[name], idx[name]],
            "requests": req,
            "key": old["key"],
            "flags": flags,
        }

    archive(out, stamp, first, evaluate, tables)
    part = "first" if first else "all"
    if not first:
        print("carc_support.csv", digest(out / part / "carc_support.csv"))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "peers", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
