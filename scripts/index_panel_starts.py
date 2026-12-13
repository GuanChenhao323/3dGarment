"""Exact unsigned training support for first and second panels before and after reordering."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import END, NEXT
from audit_external_search import TOTAL
from audit_stitch_novelty import records
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, N, roster
from measure_external_fronts import reference
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from stitch_topology import decoded, structure
from trace_panel_search import edges, partners, unsigned_token

from sewable.gen.train import target_of


def insert(node, seq):
    for v in seq:
        node = node.setdefault(v, {})


def follow(node, seq):
    for v in seq:
        node = node.get(v)
        if node is None:
            return None
    return node


def add_graph(original, permuted, graph):
    sizes, _ = graph
    if len(sizes) < 2:
        raise ValueError("Not a multipanel example")
    mate = partners(graph)
    end = END if len(sizes) == 2 else NEXT
    for i, p in enumerate(sizes):
        live = []
        a = tuple(edges(p, sizes[p], 0, live, mate)) + (NEXT,)
        row = permuted
        for t in a:
            row = row.setdefault(t, {})
        for j, q in enumerate(sizes):
            if p == q:
                continue
            b = tuple(edges(q, sizes[q], 0, list(live), mate)) + (end,)
            insert(row, b)
            if i == 0 and j == 1:
                insert(original, a + b)


def coverage(graph, tree):
    sizes, links = graph
    mate = partners(graph)
    joined = {frozenset((a[0], b[0])) for a, b, _ in links if a[0] != b[0]}
    end = END if len(sizes) == 2 else NEXT
    singles = set()
    pairs = set()
    for p in sizes:
        for i in range(sizes[p]):
            live = []
            a = tuple(edges(p, sizes[p], i, live, mate)) + (NEXT,)
            node = follow(tree, a)
            if node is None:
                continue
            singles.add(p)
            for q in sizes:
                if q == p or (p, q) in pairs:
                    continue
                for j in range(sizes[q]):
                    b = tuple(edges(q, sizes[q], j, list(live), mate)) + (end,)
                    if follow(node, b) is not None:
                        pairs.add((p, q))
                        break
    connected = joined.intersection(frozenset(x) for x in pairs)
    return {
        "first": int(bool(singles)),
        "second": int(bool(pairs)),
        "attached": int(bool(connected)),
        "singles": len(singles),
        "every": int(len(singles) == len(sizes)),
        "edges": len(connected),
        "every_edge": int(bool(joined) and len(connected) == len(joined)),
    }


def inventory(data, n):
    f = data / "shapes.npz"
    meta = read(data / "protocol.json")
    if digest(f) != meta["files"][f.name] or meta["pilot"]:
        raise ValueError("Changed training inputs")
    with np.load(f, allow_pickle=False) as z:
        offsets = z["offsets"]
        a = z["steps"][:, 0]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(a):
        raise ValueError("Wrong training split")
    seen = set()
    original = {}
    permuted = {}
    for i, (lo, hi) in enumerate(itertools.pairwise(offsets[: n + 1]), 1):
        stream = tuple(unsigned_token(t) for t in a[lo:hi].tolist())
        if stream not in seen:
            add_graph(original, permuted, shape(list(stream)))
            seen.add(stream)
        if i % 1000 == 0:
            print(i, len(seen), flush=True)
    return {"native": original, "reordered": permuted}


def measure(g, trees):
    a, b = (coverage(g, trees[k]) for k in ("native", "reordered"))
    if any(a[k] > b[k] for k in a):
        raise ValueError("Reordering cannot remove native prefixes")
    return {
        "panels": len(g[0]),
        "contacts": len({frozenset((u[0], v[0])) for u, v, _ in g[1] if u[0] != v[0]}),
        "native": a,
        "reordered": b,
    }


def run(data, paired, audit, out, first):
    exp = read(audit / "protocol.json")
    proof = read(audit / "all/done.json")
    val = paired / "geometry.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or proof["source"] != digest(audit / "protocol.json")
        or exp["paired"] != digest(paired / "paired.json")
        or exp["helpers"] != signature(exp["helpers"])
        or exp["code"] != digest(Path(__file__).with_name("audit_external_search.py"))
        or read(data / "protocol.json")["paired"] != exp["paired"]
        or read(paired / "paired.json")["val"]["geometry"]["sha256"] != digest(val)
    ):
        raise ValueError("Wrong audit")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "audit": digest(audit / "all/done.json"),
            "data": digest(data / "protocol.json"),
            "code": digest(Path(__file__)),
        },
    )
    if not first and read(out / "first/done.json")["source"] != digest(
        out / "protocol.json"
    ):
        raise ValueError("Check pilot first")
    part = "first" if first else "all"
    nt = 128 if first else 10000
    trees = inventory(data, nt)
    internal = list(records(val))
    cases = roster()
    rows = []
    files = {}
    for arm in ("internal", "original"):
        for j in range((8 if arm == "internal" else N) if first else TOTAL):
            name = f"{arm}_{j + 1:03d}.json"
            f = audit / name
            if digest(f) != proof["files"][name]:
                raise ValueError("Wrong target manifest")
            item = read(f)
            if arm == "original":
                gt, src, error = reference(cases[j])
                if (
                    error
                    or item["label"] != src
                    or cases[j]["family"] != item["family"]
                ):
                    raise ValueError("Different external case")
                graph = decoded(gt)
            else:
                if item["label"] != internal[j]["design_id"]:
                    raise ValueError("Different internal case")
                graph = structure(json.loads(target_of(internal[j])))
            info = measure(graph, trees)
            saved = part + "_" + name
            record_json(out / saved, {"case": digest(f), "results": info})
            files[saved] = digest(out / saved)
            rows.append((item["family"], info))
    table = []
    for s in ("internal", "external", *FAMILIES):
        seq = [r for k, r in rows if k == s or (s == "external" and k != "internal")]
        for arm in trees:
            table.append(
                {
                    "support": s,
                    "train": nt,
                    "order": arm,
                    "n": len(seq),
                    "panels": sum(r["panels"] for r in seq),
                    "contacts": sum(r["contacts"] for r in seq),
                    **{k: sum(r[arm][k] for r in seq) for k in seq[0][arm]},
                }
            )
    finish(out, part, files, {"inventory.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "paired", "audit", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
