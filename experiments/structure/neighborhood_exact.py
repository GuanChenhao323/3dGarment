"""Cross-check S74 using a color-refined exact multigraph matcher."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_port_neighborhood as original
from sewable.gen.stitch_program import compact

base = original.base
src = original.src
g = original.g
prev = original.prev
selected = original.selected
STUDY = original.STUDY + "_exact"
PRED = original.PRED
PRIOR = original.PRIOR
contrast = original.contrast
tables = original.tables


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "networkx": nx.__version__,
        "prior": original.protocol(features, paired, refs),
    }


class Refined:
    def __init__(self):
        self.colors = {}
        self.contours = {}
        self.buckets = defaultdict(list)
        self.n = 0

    def graph_id(self, vertices, links):
        a = nx.Graph()
        a.add_nodes_from(vertices)
        for (u, v), n in Counter(tuple(sorted(pair)) for pair in links).items():
            a.add_edge(u, v, count=n)
        # Shared exact tuple dictionary. Stop only after the color partition stabilizes.
        colors = {u: 0 for u in a}
        for depth in range(len(a)):
            b = {}
            for u in a:
                key = (
                    depth,
                    colors[u],
                    tuple(
                        sorted((d["count"], colors[v], u == v) for v, d in a[u].items())
                    ),
                )
                b[u] = self.colors.setdefault(key, len(self.colors) + 1)
            stable = len(set(b.values())) == len(set(colors.values()))
            colors = b
            if stable:
                break
        nx.set_node_attributes(a, colors, "color")
        key = tuple(sorted(colors.values()))
        for j, h in self.buckets[key]:
            if nx.is_isomorphic(
                a,
                h,
                node_match=lambda u, v: u["color"] == v["color"],
                edge_match=lambda u, v: u["count"] == v["count"],
            ):
                return j
        self.buckets[key].append((self.n, a))
        self.n += 1
        return self.n - 1

    def index(self, raw):
        k = selected.old.contour_key(*raw)
        if k not in self.contours:
            sizes, stitches = raw
            j = self.graph_id(sizes, [(u, v) for (u, _), (v, _), _ in stitches])
            self.contours[k] = (j, len(self.contours))
        return self.contours[k]


def rows(features, root, paired, refs, ids):
    new = g.sp.verify(root / src.STUDY, PRED)
    old = g.sp.verify(root / src.src.STUDY, src.PRIOR)
    baseline = g.sp.verify(root / prev.STUDY, PRIOR)
    bound = g.sp.verify(root / prev.prev.STUDY, prev.PRIOR)
    if read(new[0] / "protocol.json") != src.protocol(features, paired) or read(
        baseline[0] / "protocol.json"
    ) != prev.protocol(features, paired, refs):
        raise ValueError("Protocol drift")
    previous = root / original.STUDY
    if read(previous / "protocol.json") != original.protocol(features, paired, refs):
        raise ValueError("Unexpected original")
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        a, b, c, d = [checked(*v, i) for v in (new, old, baseline, bound)]
        if a["input"] != old[1][f] or c["input"] != [old[1][f], bound[1][f]]:
            raise ValueError("Parent drift")
        cat = Refined()
        target = cat.index(
            selected.old.structure(json.loads(truth[i - 1]["geometry_text"]))
        )
        items = a["items"]
        j = a["old"]
        controls = b["selected"]["named"]
        if items[j]["plan"] != controls["defer"]["plan"]:
            raise ValueError("Old winner changed")
        first = cat.index(selected.layout.layout(controls["control"]["plan"]))
        keys = [cat.index(selected.layout.layout(t["plan"])) for t in items]
        hits = [int(k[0] == target[0]) for k in keys]
        old_truth = c["scores"]["named"]
        reachable = d["scores"]["typed"]["named"]["unsigned"]
        if not a["cap"] and max(hits) != reachable:
            raise ValueError("Different graph support")
        if (
            hits[j],
            int(keys[j] == target),
            int(first[0] == target[0]),
            int(first == target),
        ) != tuple(
            old_truth[k] for k in ("graph", "contour", "base_graph", "base_contour")
        ):
            raise ValueError("Old controls drift")
        scores = {}
        for m in src.ARMS:
            k = a["picked"][m]
            values = [v["scores"][m] for v in items]
            scores[m] = {
                **contrast(k, j, old_truth["base_graph"], hits, values),
                "contour": int(keys[k] == target),
                "contour_gain": int(keys[k] == target and keys[j] != target),
                "contour_loss": int(keys[k] != target and keys[j] == target),
                "contour_gain_original": int(keys[k] == target and first != target),
                "contour_loss_original": int(keys[k] != target and first == target),
                "changed": int(keys[k][0] != keys[j][0]),
                "graphs": len({t[0] for t in keys}),
                "available": max(hits),
                "cap": a["cap"],
                "old": hits[j],
                "old_contour": int(keys[j] == target),
            }
        record = {
            "rank": i,
            "input": [new[1][f], baseline[1][f]],
            "scores": scores,
            "novel": c["novel"],
            "unseen": c["unseen"],
        }

        prior = previous / f
        if (i <= 349 or (previous / "all/done.json").exists()) and read(prior) != {
            **record,
            "source": digest(previous / "protocol.json"),
        }:
            raise ValueError("Independent grade mismatch")
        yield record


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
