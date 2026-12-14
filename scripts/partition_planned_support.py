"""Partition unsigned topology novelty before evaluating the generated rules."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from audit_sewn_order import incidence, sewn
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_planned_stitches import ARMS, STAGES
from measure_external_fronts import unsigned
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure

GROUPS = ("new_graph", "new_order", "new_gaps", "new_splits", "seen")


class Inventory:
    def __init__(self):
        self.graphs = defaultdict(list)
        self.orders = set()
        self.gaps = set()
        self.full = set()

    @staticmethod
    def bucket(g):
        return tuple(sorted((d, g.number_of_edges(v, v)) for v, d in g.degree()))

    def add(self, data):
        u = unsigned(data)
        full = contour_key(*u)
        if full in self.full:
            return
        self.full.add(full)
        self.gaps.add(contour_key(*u, True))
        self.orders.add(sewn(u, False))
        g = incidence(u)
        b = self.graphs[self.bucket(g)]
        if not any(nx.is_isomorphic(g, h) for h in b):
            b.append(g)

    def level(self, data):
        u = unsigned(data)
        g = incidence(u)
        flags = [
            any(nx.is_isomorphic(g, h) for h in self.graphs.get(self.bucket(g), ())),
            sewn(u, False) in self.orders,
            contour_key(*u, True) in self.gaps,
            contour_key(*u) in self.full,
        ]
        if flags != sorted(flags, reverse=True):
            raise ValueError("Non-nested support")
        return GROUPS[sum(flags)]


def fit(data, paired):
    cfg = read(data / "protocol.json")
    path = data / "shapes.npz"
    if (
        cfg["paired"] != paired
        or cfg["pilot"]
        or cfg["files"][path.name] != digest(path)
    ):
        raise ValueError("Training split drift")
    with np.load(path, allow_pickle=False) as z:
        offsets = z["offsets"]
        seq = z["steps"][:, 0]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(seq):
        raise ValueError("Missing cases")
    lut = Inventory()
    for t in sorted({bytes(seq[i:j].tolist()) for i, j in itertools.pairwise(offsets)}):
        lut.add(shape(list(t)))
    print(
        "levels",
        sum(map(len, lut.graphs.values())),
        len(lut.orders),
        len(lut.gaps),
        len(lut.full),
        flush=True,
    )
    return lut


def table(rows):
    data = []
    for tag in ("all", "unseen", *GROUPS):
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        for stage in STAGES:
            for a in ARMS:
                values = [r["values"][stage][a] for r in g]
                sums = {
                    k: sum(v[k] for v in values)
                    for k in (
                        "valid",
                        "panels",
                        "stitches",
                        "both",
                        "slots",
                        "degrees",
                        "graph",
                        "incidence",
                        "sewn_order",
                        "oriented",
                        "collapsed",
                        "exact",
                    )
                }
                data.append(dict(support=tag, stage=stage, method=a, n=len(g), **sums))
    return data


def run(data, paired, refs, struct, out, first):
    sm, sf = inputs(struct, "all", "grade_planned_stitches")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and sm["refs"] == digest(refs)
        and not sm["small"]
    ):
        raise ValueError("Bad study")
    pair = digest(paired / "paired.json")
    lut = fit(data, pair)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_sewn_order",
                    "measure_external_fronts",
                    "score_anonymous_beam",
                    "grade_planned_stitches",
                    "score_coupled_images",
                    "draw_port_stream",
                    "stitch_topology",
                )
            ),
            "training": digest(data / "protocol.json"),
            "paired": pair,
            "refs": sm["refs"],
            "struct": digest(struct / "protocol.json"),
            "source": digest(struct / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "partition_planned_support")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        s = checked(struct, sf, i)
        tag = lut.level(structure(json.loads(ref["geometry_text"])))
        if ("seen" if tag == "seen" else "unseen") != s["tags"][1]:
            raise ValueError("Training coverage drift")
        r = {
            "rank": i,
            "source": stamp,
            "input": sf[name],
            "tags": ["all", "seen"] if tag == "seen" else ["all", "unseen", tag],
            "values": s["results"],
        }
        if pilot and i <= 120:
            if r != checked(out, pilot, i):
                raise ValueError("Different pilot")
        else:
            record_json(out / name, r)
        files[name] = digest(out / name)
        rows.append(r)
    if len(rows) != (8 if first else 388):
        raise ValueError("Incomplete coverage")
    finish(out, "first" if first else "all", files, {"scores.csv": table(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "refs", "struct", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
