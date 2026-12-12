"""Separate structural stitch errors from geometry-based correspondence errors on archived images."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import networkx as nx
from audit_generated_correspondence import ARCHIVE
from compare_visible_repairs import pair
from predict_stitch_program import digest, record_json

from sewable.gen.schema import text_to_pattern


def adjacency(pattern):
    graph = nx.Graph()
    for name, p in pattern.panels.items():
        graph.add_node(name, size=p.n_edges())
    for s in pattern.stitches:
        a, b = s.a[0], s.b[0]
        if graph.has_edge(a, b):
            graph[a][b]["seams"] += 1
        else:
            graph.add_edge(a, b, seams=1)
    return graph


def incidence(pattern, flip=False):
    """Directed edge incidences preserve contour orientation without a chosen start vertex."""
    g = nx.DiGraph()
    for name, p in pattern.panels.items():
        center = ("p", name)
        g.add_node(center, kind="panel")
        for i, (a, b) in enumerate(p.endpoints):
            edge = ("e", name, i)
            va, vb = ("v", name, a), ("v", name, b)
            g.add_node(edge, kind="edge")
            g.add_node(va, kind="vertex")
            g.add_node(vb, kind="vertex")
            g.add_edge(center, edge)
            g.add_edge(va, edge)
            g.add_edge(edge, vb)
    for k, s in enumerate(pattern.stitches):
        seam = ("s", k)
        g.add_node(seam, kind=("seam", s.flip if flip else None))
        for ref in (s.a, s.b):
            g.add_edge(seam, ("e", *ref))
    return g


def shape_equivalent(p, g, flip=False):
    return nx.is_isomorphic(
        incidence(p, flip), incidence(g, flip), node_match=lambda a, b: a == b
    )


def exact_keys(p):
    return Counter(pair(s.a, s.b) for s in p.stitches)


def compare(p, g):
    a, b = adjacency(p), adjacency(g)
    same_adjacency = nx.is_isomorphic(a, b, edge_match=lambda x, y: x == y)
    same_sizes = sorted(v.n_edges() for v in p.panels.values()) == sorted(
        v.n_edges() for v in g.panels.values()
    )
    same_nodes = (
        same_adjacency
        and same_sizes
        and nx.is_isomorphic(
            a, b, node_match=lambda x, y: x == y, edge_match=lambda x, y: x == y
        )
    )
    same_order = same_nodes and shape_equivalent(p, g)
    same_flip = same_order and shape_equivalent(p, g, True)
    reasons = [
        (len(a) != len(b), "panel_count"),
        (len(p.stitches) != len(g.stitches), "seam_count"),
        (not same_adjacency, "panel_connectivity"),
        (not same_sizes, "edge_counts"),
        (not same_nodes, "connectivity_by_size"),
        (not same_order, "sewn_edge_order"),
        (not same_flip, "flip"),
    ]
    first = next((label for flag, label in reasons if flag), "none")
    refs = [tuple(r) for s in p.stitches for r in (s.a, s.b)]
    return {
        "first_difference": first,
        "same_panel_count": int(len(a) == len(b)),
        "same_seam_count": int(len(p.stitches) == len(g.stitches)),
        "same_adjacency": int(same_adjacency),
        "same_sizes": int(same_sizes),
        "same_adjacency_by_size": int(same_nodes),
        "same_order": int(same_order),
        "same_flip": int(same_flip),
        "identical_edge_pairs": int(exact_keys(p) == exact_keys(g)),
        "reused_edges": len(refs) - len(set(refs)),
    }


def run(root, audit, out):
    source = root / "pilot4b/geomonly/raw.jsonl"
    refs = root / "sft/freeze_v2_len/sft.test.jsonl"
    protocol = json.loads((audit / "protocol.json").read_text())
    if (
        digest(source) != ARCHIVE
        or digest(refs) != protocol["reference"]
        or protocol["archive"] != ARCHIVE
    ):
        raise ValueError("Different archive")
    with (audit / "scores.csv").open() as f:
        scores = {int(r["rank"]): r for r in csv.DictReader(f)}
    if sorted(scores) != protocol["ranks"]:
        raise ValueError("Incomplete correspondence audit")
    with source.open() as f:
        cases = {i: x for i, x in enumerate(map(json.loads, f), 1) if i in scores}
    needed = {x["garment_id"] for x in cases.values()}
    with refs.open() as f:
        truth = {
            x["garment_id"]: x for x in map(json.loads, f) if x["garment_id"] in needed
        }
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "geometry_audit": digest(audit / "scores.csv"),
            "source": ARCHIVE,
            "networkx": nx.__version__,
        },
    )
    rows = []
    for i, x in cases.items():
        r = scores[i]
        row = {"rank": i, "status": r["status"]}
        if r["status"] == "ok":
            p, _, issues = text_to_pattern(x["text"])
            g = text_to_pattern(
                "{}", geometry_text=truth[x["garment_id"]]["geometry_text"]
            )[0]
            if len(p.stitches) != int(r["n_pred"]) or len(g.stitches) != int(r["n_gt"]):
                raise ValueError("Mismatched decoded patterns")
            row.update(compare(p, g))
            row.update(
                primary_complete=int(
                    int(r["base_matches"]) == len(p.stitches) == len(g.stitches)
                ),
                unmatched=len(p.stitches) - int(r["base_matches"]),
                never=int(r["never"]),
                ambiguous=int(r["ambiguous"]),
                skipped=sum(
                    q.startswith("stitch #") and "skipped" in q for q in issues
                ),
                count_warning=int(
                    any(
                        q.startswith(("meta.n_panels", "meta.n_stitches"))
                        for q in issues
                    )
                ),
            )
        rows.append(row)
        if i % 25 == 0:
            print(i, flush=True)
    valid = [x for x in rows if x["status"] == "ok"]
    summary = {
        "status": dict(Counter(x["status"] for x in rows)),
        "first_difference": dict(Counter(x["first_difference"] for x in valid)),
    }
    for mode in ("same_order", "same_flip", "same_adjacency", "identical_edge_pairs"):
        yes = [x for x in valid if x[mode]]
        summary[mode] = {
            "n": len(yes),
            "incomplete": sum(not x["primary_complete"] for x in yes),
            "unmatched": sum(x["unmatched"] for x in yes),
            "never": sum(x["never"] for x in yes),
            "complete_but_different": sum(
                x["primary_complete"] and not x[mode] for x in valid
            ),
        }
    for key in ("skipped", "count_warning", "reused_edges"):
        summary[key] = sum(x[key] > 0 for x in valid)
    with (out / "topology.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(valid[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    record_json(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "audit", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    run(a.root, a.audit, a.out)
