"""Test whether predicted gather neighbors may reference common quantities."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
from bound_default_gather import minimum
from bound_monotone_gathers import MIN, SEAL, intervals
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_program_peers import DEVELOPMENT, archive
from predict_stitch_program import digest
from project_stitch_addresses import answers
from seam_fragments import signature
from stitch_topology import structure

PLAN = Path("docs/gather-scalar-groups.md")
OLD = "a2e73c1c3f9ae3602b8fb557837f8cb7ad16b392b0dde32d5f068e85aff8f569"
METHODS = ("garment", "component", "donor", "receiver", "pair", "stitch")


def groups(donors, mate):
    graph = nx.Graph()
    for u in donors:
        graph.add_edge(u[0], mate[u][0])
    ids = {v: min(c) for c in nx.connected_components(graph) for v in c}
    return {
        u: dict(
            zip(
                METHODS,
                (0, ids[u[0]], u[0], mate[u][0], (u[0], mate[u][0]), u),
                strict=True,
            )
        )
        for u in donors
    }


def cover(limits, labels):
    by_group = defaultdict(list)
    for u, pair in limits.items():
        by_group[labels[u]].append(pair)
    req = []
    for items in by_group.values():
        lo = max(x for x, y in items)
        hi = min(y for x, y in items)
        if lo > hi:
            return None
        req.append((lo, hi))
    return len(minimum(req))


def estimate(maps, mate):
    counts = {}
    answers = {m: [] for m in METHODS}
    rosters = None
    for a in maps:
        if any(r["kind"] == "ease" and not r["original"] for r in a):
            continue
        limits = {}
        for r in a:
            if r["kind"] == "gather":
                interval = intervals([r], "generated", "fixed")
                limits[tuple(r["u"])] = (
                    interval[0][1:] if interval else (MIN, float("inf"))
                )
        if rosters is None:
            rosters = groups(limits, mate)
        if set(limits) != set(rosters):
            raise ValueError("Different gather roles")
        for m in METHODS:
            labels = {u: rosters[u][m] for u in rosters}
            counts[m] = len(set(labels.values()))
            result = cover(limits, labels)
            if result is not None:
                answers[m].append(result)
    return {
        "groups": counts,
        "values": {k: min(v) if v else None for k, v in answers.items()},
    }


def tables(rows):
    results = []
    for s, n in [("overall", 500), ("nonmodal", 303), ("other", 197)]:
        group = [
            r for r in rows if s == "overall" or r["nonmodal"] == (s == "nonmodal")
        ]
        if len(group) != n:
            raise ValueError("Subset drift")
        eligible = [r for r in group if r["groups"]]
        for m in METHODS:
            values = [r["values"][m] for r in eligible if r["values"][m] is not None]
            results.append(
                {
                    "subset": s,
                    "group": m,
                    "n": n,
                    "eligible": len(eligible),
                    "groups": sum(r["groups"][m] for r in eligible),
                    "covered": len(values),
                    "default": values.count(0),
                    "one_or_less": sum(x <= 1 for x in values),
                    "two_or_less": sum(x <= 2 for x in values),
                    "three_or_less": sum(x <= 3 for x in values),
                    "max": max(values, default=0),
                }
            )
    return {"gathertie_coverage.csv": results}


def run(val, root, first, published):
    path = root / "gather_witnesses"
    prior = root / "default_gather"
    out = root / "gather_ties"
    meta, wi = inputs(path, "all", "enumerate_gather_witnesses")
    _, pi = inputs(prior, "all", "bound_default_gather")
    _, texts, seal = answers(val.parent / "paired", val, False)
    if (
        seal != DEVELOPMENT
        or digest(path / "all/done.json") != SEAL
        or digest(prior / "all/done.json") != OLD
    ):
        raise ValueError("Wrong inputs")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "maps": SEAL,
        "prev": OLD,
        "seal": seal,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "bound_default_gather",
                    "bound_monotone_gathers",
                    "enumerate_gather_witnesses",
                    "project_stitch_addresses",
                    "stitch_topology",
                )
            ),
        },
    }

    def sig(name):
        return [wi[name], pi[name]]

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
        print("Reproduced tied scalar bounds")
        return

    def one(i, name):
        row = checked(path, wi, i)
        prev = checked(prior, pi, i)
        if prev["input"][1] != wi[name]:
            raise ValueError("Different witnesses")
        assignments = row["maps"].get("shape", [])
        links = (
            structure(json.loads(texts["geometry"][i - 1]))[1] if assignments else []
        )
        mate = {u: v for a, b, _ in links for u, v in ((a, b), (b, a))}
        result = estimate(assignments, mate)
        if result["values"]["stitch"] != min(
            (len(a["values"]) for a in prev["assignments"]), default=None
        ):
            raise ValueError("Changed interval cover")
        return {"input": sig(name), "nonmodal": row["nonmodal"], **result}

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
