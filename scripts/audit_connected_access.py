"""Locate losses between component availability, one swap, port matching and truncation."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise, permutations
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from probe_opening_bits import canonical
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure
from swap_connected_panels import library, serialize, substitute


def masks(graph):
    sizes, edges = graph
    flips = {a: int(f) for x, y, f in edges for a in (x, y)}

    def ring(p, n):
        r = tuple(flips.get((p, i), -1) for i in range(n))
        return min(r[j:] + r[:j] for j in range(n))

    return {p: ring(p, n) for p, n in sizes.items()}


def compatible(db, goal):
    donors = defaultdict(list)
    hosts = []
    for i, (rings, parts) in db.items():
        for sig, group in parts.items():
            flips = tuple(sorted(f for _, f in sig))
            for x in group:
                inside = tuple(sorted(rings[p] for p in x.group))
                donors[flips, inside].append((i, x))
                kept = Counter(r for p, r in rings.items() if p not in x.group)
                if kept <= goal:
                    needed = tuple(sorted((goal - kept).elements()))
                    hosts.append((i, x, (flips, needed)))
    for i, x, k in hosts:
        for j, y in donors[k]:
            if i != j:
                yield i, x, j, y


def swaps(x, y, relax):
    if not relax:
        if x.signature == y.signature:
            yield y, tuple(range(len(y.ports)))
        return
    for perm in permutations(range(len(y.ports))):
        ports = tuple(y.ports[k] for k in perm)
        if all(a[-1] == b[-1] for a, b in zip(x.ports, ports, strict=True)):
            yield (
                replace(y, signature=x.signature, ports=ports, internal_key=None),
                perm,
            )


def search(db, graph, known):
    target = contour_key(*graph)
    goal = Counter(masks(graph).values())
    for relax in (False, True):
        for i, x, j, y in compatible(db, goal):
            for z, perm in swaps(x, y, relax):
                swap = substitute(x, z)
                if swap is None:
                    continue
                sizes, edges = swap
                if contour_key(dict(enumerate(sizes)), edges) != target:
                    continue
                t = serialize(sizes, edges)
                if t is None:
                    continue
                if tuple(canonical(t)) in known or contour_key(*shape(t)) != target:
                    raise ValueError("Unexpected training match or serialization error")
                return {
                    "relaxed": 1,
                    "ordered": int(not relax),
                    "host": i,
                    "donor": j,
                    "remove": x.group,
                    "insert": y.group,
                    "permutation": perm,
                    "actions": t,
                }
    return {"relaxed": 0, "ordered": 0}


def run(paired, refs, data, proposed, graded, out, first):
    a, af = inputs(proposed, "all", "propose_connected_panels")
    b, bf = inputs(graded, "all", "score_connected_panels")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or b["inputs"][3] != digest(proposed / "protocol.json")
        or a["train"] != digest(data / "protocol.json")
        or a["paired"] != digest(paired / "paired.json")
        or b["refs"] != digest(refs)
        or read(data / "protocol.json")["files"]["shapes.npz"]
        != digest(data / "shapes.npz")
    ):
        raise ValueError("Different source")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
        train = [tokens[i:j].tolist() for i, j in pairwise(z["offsets"])]
    known = {tuple(canonical(t)) for t in train}
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **a["helpers"],
                **b["helpers"],
                **signature(
                    (
                        "propose_connected_panels",
                        "score_connected_panels",
                        "probe_opening_bits",
                    )
                ),
            },
            "inputs": [digest(d / "all/done.json") for d in (proposed, graded)],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "audit_connected_access")[1]
    files = {}
    rows = []
    eligible = 0
    for i, ref in enumerate(cohort(paired, refs), 1):
        score = checked(graded, bf, i)
        gen = checked(proposed, af, i)
        f = f"case_{i:03d}.json"
        if score["input"][3] != af[f]:
            raise ValueError("Wrong proposal")
        row = {
            "rank": i,
            "input": [af[f], bf[f]],
            "source": stamp,
            "unseen": int(score["unseen"]),
        }
        if score["unseen"]:
            row.update(
                reachable=score["reachable"],
                whole=score["whole"],
                capped=score["results"]["connected"]["pool"]["exact"],
                relaxed=0,
                ordered=0,
            )
            if score["reachable"]:
                db = {
                    j: (
                        dict(enumerate(masks(shape(train[j])).values())),
                        library(train[j]),
                    )
                    for j in gen["retrieved"]
                }
                row.update(
                    search(db, structure(json.loads(ref["geometry_text"])), known)
                )
                eligible += 1
                print("searched", eligible, flush=True)
            if (
                not row["capped"]
                <= row["ordered"]
                <= row["relaxed"]
                <= row["reachable"]
            ):
                raise ValueError("Coverage inversion")
            rows.append(row)
        record_json(out / f, json.loads(json.dumps(row)))
        files[f] = digest(out / f)
        if f in pilot and files[f] != pilot[f]:
            raise ValueError("Pilot changed")
        if first and eligible == 3:
            break
    table = [
        {
            "support": "unseen",
            "n": len(rows),
            **{
                k: sum(r[k] for r in rows)
                for k in ("whole", "reachable", "relaxed", "ordered", "capped")
            },
        }
    ]
    finish(out, "first" if first else "all", files, {"capacity.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "data", "proposed", "graded", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
