"""Recheck unfamiliar incidence and cyclic order using separate parsing and directed isomorphism."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import networkx as nx
import numpy as np
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature

FIELDS = ("incidence", "sewn_order", "oriented", "collapsed", "exact")


def trace(seq):
    sizes = []
    pending = []
    seams = []
    j = 0
    if seq[-1] != END:
        raise ValueError("No end")
    for i, t in enumerate(seq):
        if t in (NEXT, END):
            if j < 3 or (t == END and i != len(seq) - 1):
                raise ValueError("Bad ring")
            sizes.append(j)
            j = 0
            continue
        addr = (len(sizes), j)
        if t >= CLOSE:
            k = len(pending) - 1 - (t - CLOSE)
            if k < 0:
                raise ValueError("Missing opening")
            v, f = pending.pop(k)
            seams.append((v, addr, f))
        elif t >= OPEN:
            pending.append((addr, (t - OPEN) % 2))
        elif t != FREE:
            raise ValueError("Unknown position")
        j += 1
    if pending or not seams:
        raise ValueError("Missing seam")
    return dict(enumerate(sizes)), seams


def reference(s):
    r = json.loads(s)
    p = {v["name"]: len(v["edges"]) for v in r["panels"]}
    # Paired references append two numeric fields to the topology triple.
    # Neither value is input to this independent graph comparison.
    stitches = []
    for u, v, f, *extra in r["stitches"]:
        if f not in (0, 1) or len(extra) not in (0, 2):
            raise ValueError("Unexpected reference stitch")
        stitches.append((tuple(u), tuple(v), f))
    return p, stitches


def graph(data):
    sizes, pairs = data
    g = nx.Graph()
    g.add_nodes_from(sizes)
    counts = Counter(frozenset((u[0], v[0])) for u, v, _ in pairs)
    for e, n in counts.items():
        a, b = min(e), max(e)
        g.add_edge(a, b, count=n)
    return g


def signature_key(data):
    sizes, pairs = data
    d = Counter(h for u, v, _ in pairs for h, _ in (u, v))
    return tuple(sorted(d[a] for a in sizes))


def isomorphic(a, b):
    return nx.is_isomorphic(a, b, edge_match=lambda x, y: x["count"] == y["count"])


def rings(data, level):
    # One node per occupied edge with a directed cyclic successor plus one
    # connector per seam. Color by the free run after each occupied edge.
    sizes, seams = data
    g = nx.DiGraph()
    positions = defaultdict(set)
    for j, (u, v, f) in enumerate(seams):
        node = ("stitch", j)
        g.add_node(node, color=("pair", f if level >= 2 else 0))
        for h, k in (u, v):
            if k in positions[h] or not 0 <= k < sizes[h]:
                raise ValueError("Bad address")
            positions[h].add(k)
            g.add_edge(node, ("edge", h, k))
    for h, n in sizes.items():
        ix = sorted(positions[h])
        if not ix:
            g.add_node(("free", h), color=("empty", n if level == 4 else 0))
        for i, j in zip(ix, ix[1:] + ix[:1], strict=True):
            gap = (j - i - 1) % n
            val = gap if level == 4 else int(level == 3 and gap > 0)
            g.add_node(("edge", h, i), color=("port", val))
            g.add_edge(("edge", h, i), ("edge", h, j))
    return g


def verify(data, target):
    passed = int(isomorphic(graph(data), graph(target)))
    flags = [passed]
    for k in range(1, 5):
        if passed:
            passed = int(
                nx.is_isomorphic(
                    rings(data, k),
                    rings(target, k),
                    node_match=lambda x, y: x["color"] == y["color"],
                )
            )
        flags.append(passed)
    return dict(zip(FIELDS, flags, strict=True))


def training(data, paired):
    cfg = read(data / "protocol.json")
    path = data / "shapes.npz"
    if (
        cfg["paired"] != paired
        or cfg["pilot"]
        or cfg["files"][path.name] != digest(path)
    ):
        raise ValueError("Unexpected training split")
    with np.load(path, allow_pickle=False) as z:
        offsets = z["offsets"]
        seq = z["steps"][:, 0]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(seq):
        raise ValueError("Missing actions")
    seen = defaultdict(list)
    for u, v in pairwise(offsets):
        p = trace(seq[u:v].tolist())
        seen[signature_key(p)].append(graph(p))
    return seen


def tables(rows):
    out = []
    for a in ("geometry", "program"):
        for m in ("original", "joint"):
            vals = [r["values"][a][m] for r in rows]
            out.append(
                dict(
                    support="new_graph",
                    arm=a,
                    method=m,
                    n=len(rows),
                    **{k: sum(v[k] for v in vals) for k in vals[0]},
                )
            )
    return {"scores.csv": out}


def run(data, paired, refs, decoded, graded, out, first):
    dm, df = inputs(decoded, "all", "decode_aligned_quotas")
    gm, gf = inputs(graded, "all", "grade_aligned_quotas")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and gm["refs"] == digest(refs)
        and gm["decoded"] == digest(decoded / "protocol.json")
        and dm["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Unmatched sources")
    seen = training(data, dm["paired"])
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                ("anonymous_pattern", "draw_port_stream", "score_coupled_images")
            ),
            "training": digest(data / "protocol.json"),
            "refs": gm["refs"],
            "sources": [digest(q / "all/done.json") for q in (decoded, graded)],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    pilot = None if first else inputs(out, "first", "check_slot_incidence")[1]
    for i, ref in enumerate(cohort(paired, refs)[112:500], 113):
        name = f"case_{i:03d}.json"
        old = checked(graded, gf, i)
        target = reference(ref["geometry_text"])
        g = graph(target)
        same = seen.get(signature_key(target), ())
        novel = not any(isomorphic(g, v) for v in same)
        if novel != ("new_graph" in old["tags"]):
            raise ValueError("Different novelty decision")
        if not novel:
            continue
        d = checked(decoded, df, i)
        if old["input"] != df[name]:
            raise ValueError("Changed prediction")
        plan = d["plans"]["aligned"]
        values = {}
        for a in ("geometry", "program"):
            values[a] = {}
            for m in ("original", "joint"):
                p = trace(plan[a][m])
                q = verify(p, target)
                q["degrees"] = int(signature_key(p) == signature_key(target))
                if any(v != old["results"]["aligned"][a][m][k] for k, v in q.items()):
                    raise ValueError("Independent check disagrees")
                q["fewer_free"] = int(
                    q["collapsed"] and sum(p[0].values()) < sum(target[0].values())
                )
                q["same_size"] = int(
                    q["incidence"] and sum(p[0].values()) == sum(target[0].values())
                )
                values[a][m] = q
        row = {
            "rank": i,
            "source": stamp,
            "input": df[name],
            "training_candidates": len(same),
            "values": values,
        }
        if pilot and len(rows) < 2 and checked(out, pilot, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
        if first and len(rows) == 2:
            break
    if len(rows) != (2 if first else 34):
        raise ValueError("Missing novelty rows")
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "refs", "decoded", "graded", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
