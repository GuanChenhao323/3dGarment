"""Measure upper bounds for anonymous boundary and seam-role composition."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import config
from fragment_cover import Layout, graph, partition, verify
from generate_connected_donors import library
from grade_connected_donors import SEALED
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from trace_command_transfer import LABELS, SOURCES

WIDTH = 4
SCOPE = ("nearest32", "nearest64", "shift64", "all")
LEVELS = ("boundary", "roles")


def codes(table):
    layout = Layout(table)
    cuts = list(layout.fragments(WIDTH))
    return [{m: layout.code(m, typed) for m in cuts} for typed in (False, True)]


def index(bank, requested):
    groups = defaultdict(int)
    for i, row in enumerate(bank):
        groups[row] |= 1 << i
    for j, (row, ids) in enumerate(groups.items()):
        if j % 1000 == 0:
            print("indexed", j, "of", len(groups), flush=True)
        for store, pieces in zip(requested, codes(row), strict=True):
            for key, _ in pieces.values():
                if key in store:
                    store[key] |= ids


def solve(t, choices, src, lookup, level, bank):
    possible = {m for m, (key, _) in choices.items() if src[key]}
    cover = [partition(c, possible) for c in t.components]
    if None in cover:
        return None
    recipe = []
    for part in cover:
        for m in part:
            key, dest = choices[m]
            row = src[key]
            first = (row & -row).bit_length() - 1
            source = lookup(first)[level][key]
            recipe.append((first, source, dest))
    verify(t, bank, recipe, bool(level), WIDTH)
    return {"max": max(map(len, cover)), "count": len(recipe), "recipe": recipe}


def tables(rows, first):
    if first:
        return {}
    totals = []
    paired = []
    for subset, n in SUPPORT.items():
        group = [r for r in rows if subset == "all" or r[subset]]
        if len(group) != n:
            raise ValueError("Cohort drift")
        for level in LEVELS:
            for scope in SCOPE:
                items = [r["scores"][level][scope] for r in group]
                totals.append(
                    {
                        "subset": subset,
                        "n": n,
                        "metric": level,
                        "pool": scope,
                        "intact": sum(bool(v) and v["max"] == 1 for v in items),
                        "two": sum(bool(v) and v["max"] <= 2 for v in items),
                        "more": sum(bool(v) and v["max"] > 2 for v in items),
                        "any": sum(bool(v) for v in items),
                        "failed": sum(v is None for v in items),
                        "pieces": sum(v["count"] for v in items if v),
                    }
                )
            for cap in (2, 100000):

                def allowed(z, cap=cap):
                    return bool(z) and z["max"] <= cap

                pairs = [
                    tuple(
                        allowed(r["scores"][level][k]) for k in ("nearest64", "shift64")
                    )
                    for r in group
                ]
                paired.append(
                    {
                        "subset": subset,
                        "n": n,
                        "metric": level,
                        "limit": str(cap) if cap == 2 else "any",
                        "both": pairs.count((True, True)),
                        "only_real": pairs.count((True, False)),
                        "only_shift": pairs.count((False, True)),
                        "neither": pairs.count((False, False)),
                    }
                )
    return {"piececover_support.csv": totals, "piececover_retrieval.csv": paired}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "fragment_cover"
    src = root / "connected_donors"
    near, idx = inputs(src, "all", "generate_connected_donors")
    name, code, h = SOURCES[1]
    old = root / name
    info, prev = inputs(old, "all", code)
    if (
        digest(src / "all/done.json") != SEALED
        or digest(old / "all/done.json") != h
        or near["training"] != config(paired)
        or info["refs"] != digest(refs)
        or info["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed inputs")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "fragment_cover",
                "connected_seam_cuts",
                "audit_ordered_instructions",
                "generate_connected_donors",
                "grade_connected_donors",
                "fit_stitch_address_table",
                "trace_command_transfer",
                "marginal_draw",
                "grade_typed_links",
                "score_stitch_program",
                "score_rule_recovery",
                "score_coupled_images",
                "stitch_topology",
                "compare_vertex_transfer",
                "draw_port_stream",
            )
        ),
        "sources": [SEALED, h],
        "plan": digest(Path("docs/fragment-cover.md")),
    }
    ranks = list(PILOT if first else range(1, 501))
    truth = cohort(paired, refs)
    targets = {}
    requested = [{}, {}]
    for i in ranks:
        r = truth[i - 1]
        target = graph(
            structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
        )
        targets[i] = target
        for store, pieces in zip(requested, codes(target), strict=True):
            for key, _ in pieces.values():
                store[key] = 0
    bank = [graph((s, t), ops=ops) for s, t, ops in library(paired)]
    index(bank, requested)

    @lru_cache(128)
    def lookup(i):
        return [{key: order for key, order in row.values()} for row in codes(bank[i])]

    rows = []
    for i in ranks:
        j = (i - 1 + 250) % 500 + 1
        a, b = [checked(src, idx, k)["neighbors"] for k in (i, j)]
        if any(
            len(v) != len(set(v)) or len(v) != 64 or min(v) < 0 or max(v) >= 10000
            for v in (a, b)
        ):
            raise ValueError("Wrong retrieval")
        masks = [sum(1 << k for k in v) for v in (a[:32], a, b)] + [-1]
        ref = checked(old, prev, i)
        t = Layout(targets[i])
        scores = {}
        for level, pieces in enumerate(codes(t.table)):
            result = {}
            for pool, mask in zip(SCOPE, masks, strict=True):
                allowed = {
                    key: requested[level][key] & mask for key, _ in pieces.values()
                }
                result[pool] = solve(t, pieces, allowed, lookup, level, bank)
            limits = {k: v["max"] if v else 10**6 for k, v in result.items()}
            if (
                not limits["all"] <= limits["nearest64"] <= limits["nearest32"]
                or limits["all"] > limits["shift64"]
            ):
                raise ValueError("Broken inclusion")
            if level:
                for k, v in result.items():
                    x = scores["boundary"][k]
                    if v and (not x or x["max"] > v["max"]):
                        raise ValueError("Labels created structure")
            scores[LEVELS[level]] = result
        keys = [f[f"case_{k:03d}.json"] for f, k in [(prev, i), (idx, i), (idx, j)]]
        rows.append(
            {
                "rank": i,
                "input": keys,
                **{k: ref[k] for k in LABELS},
                "scores": json.loads(json.dumps(scores)),
            }
        )
    part = "first" if first else "all"
    t = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, t)
    info, files = inputs(out, part, Path(__file__).stem)
    if info != stamp:
        raise ValueError("Changed protocol")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed case")
    for name, data in t.items():
        f = out / part / name
        if (
            render(data) != f.read_bytes()
            or published
            and render(data) != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Table drift")
        print(name, digest(f))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("refs", type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
