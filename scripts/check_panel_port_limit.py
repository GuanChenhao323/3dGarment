"""Separate missing panel labels from excessive port width and incompatible covers."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import config
from fragment_cover import Layout, graph, verify
from generate_connected_donors import library
from grade_typed_links import SUPPORT
from marginal_draw import seal
from measure_fragment_cover import SCOPE, SEALED, codes, index
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from trace_command_transfer import LABELS

OLD = "65b4b6c09c5be71efca72eaffd45cb2fb7e7a6cc9e30687ac2e5cf3efddabe55"
LEVELS = ("boundary", "type", "roles")


def types(row):
    return tuple((u, v, f, r if r < 2 else r - r % 2) for u, v, f, r in row)


def singletons(table):
    t = Layout(table)
    u = Layout(types(table))
    return [
        [obj.code(1 << i, k != 0) for i in range(len(t.panels))]
        for k, obj in enumerate((t, u, t))
    ]


def failure(keys, mask, limit, complete, panels):
    union = 0
    for m, (k, _) in keys.items():
        if limit[k] & mask:
            union |= m
    if complete:
        if union != panels:
            raise ValueError("Bounded proof without local coverage")
        return "passed"
    return "conflict" if union == panels else "width"


def assess(target, donors, exact, orig, bank, typebank, lookup, cache):
    t = Layout(target)
    n = len(t.panels)
    cap = max(sum(row.values()) for row in t.counts)
    result = {}
    bounded = codes(target)
    groups = singletons(target)
    for pool, mask in donors.items():
        out = {}
        for j, k in enumerate(LEVELS):
            recipe = []
            absent = []
            for i, (label, order) in enumerate(groups[j]):
                eligible = lookup[j][label] & mask
                if not eligible:
                    absent.append(i)
                    continue
                src = (eligible & -eligible).bit_length() - 1
                source = next(seq for key, seq in cache(src)[j] if key == label)
                recipe.append((src, source, order))
            reason = "missing" if absent else "free"
            if not absent:
                check = Layout(types(target)) if j == 1 else t
                verify(check, typebank if j == 1 else bank, recipe, j != 0, cap)
            if j != 1:
                old = orig["scores"][k][pool]
                if absent and old:
                    raise ValueError("Cap enlarged grammar")
                if not absent:
                    reason = failure(
                        bounded[j // 2], mask, exact[j // 2], old, (1 << n) - 1
                    )
            out[k] = {"miss": absent, "reason": reason, "recipe": recipe}
        for first, second in itertools.pairwise(LEVELS):
            if set(out[first]["miss"]) - set(out[second]["miss"]):
                raise ValueError("Labels created panels")
        result[pool] = out
    return n, cap, result


def tables(rows, first):
    if first:
        return {}
    totals = []
    hist = []
    for sub, n in SUPPORT.items():
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Design count")
        for pool in SCOPE:
            for k in LEVELS:
                items = [r["scores"][pool][k] for r in group]
                totals.append(
                    {
                        "subset": sub,
                        "n": n,
                        "pool": pool,
                        "metric": k,
                        "available": sum(not v["miss"] for v in items),
                        "missing_panels": sum(len(v["miss"]) for v in items),
                        "panels": sum(r["panels"] for r in group),
                        **{
                            a: sum(v["reason"] == a for v in items)
                            if k != "type" or a == "missing"
                            else ""
                            for a in ("passed", "missing", "width", "conflict")
                        },
                    }
                )
            for cap in sorted({r["cap"] for r in group}):
                cases = [
                    r
                    for r in group
                    if r["cap"] == cap
                    and r["scores"][pool]["roles"]["reason"] in ("width", "conflict")
                ]
                if cases:
                    hist.append(
                        {
                            "subset": sub,
                            "pool": pool,
                            "max_ports": cap,
                            "extra": len(cases),
                        }
                    )
    return {"unboundpanel_counts.csv": totals, "unboundpanel_caps.csv": hist}


def run(root, paired, refs, first, published):
    from functools import lru_cache

    private(root)
    out = root / "panel_port_limit"
    prior = root / "fragment_cover"
    src = root / "connected_donors"
    near, idx = inputs(src, "all", "generate_connected_donors")
    _, prev = inputs(prior, "all", "measure_fragment_cover")
    if (
        digest(src / "all/done.json") != SEALED
        or digest(prior / "all/done.json") != OLD
        or near["training"] != config(paired)
    ):
        raise ValueError("Changed cohort")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "measure_fragment_cover",
                "fragment_cover",
                "connected_seam_cuts",
                "audit_ordered_instructions",
                "generate_connected_donors",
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
        "sources": [SEALED, OLD, digest(refs)],
        "plan": digest(Path("docs/panel-port-limit.md")),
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
    typebank = [types(t) for t in bank]
    index(bank, requested)

    @lru_cache(512)
    def cache(i):
        return singletons(bank[i])

    lookup = [defaultdict(int) for _ in LEVELS]
    for i, row in enumerate(bank):
        for store, pieces in zip(lookup, cache(i), strict=True):
            for key, _ in pieces:
                store[key] |= 1 << i
    rows = []
    for i in ranks:
        j = (i - 1 + 250) % 500 + 1
        a, b = [checked(src, idx, k)["neighbors"] for k in (i, j)]
        masks = [sum(1 << k for k in v) for v in (a[:32], a, b)] + [-1]
        ref = checked(prior, prev, i)
        if ref["input"][1:] != [idx[f"case_{k:03d}.json"] for k in (i, j)]:
            raise ValueError("Changed order")
        n, cap, result = assess(
            targets[i],
            dict(zip(SCOPE, masks, strict=True)),
            requested,
            ref,
            bank,
            typebank,
            lookup,
            cache,
        )
        rows.append(
            {
                "rank": i,
                "input": prev[f"case_{i:03d}.json"],
                **{k: ref[k] for k in LABELS},
                "panels": n,
                "cap": cap,
                "scores": json.loads(json.dumps(result)),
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
