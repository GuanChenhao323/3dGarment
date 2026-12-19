"""Reference diagnostic of exact paired contexts for structural alternatives."""

import argparse
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from audit_realized_graphs import differing, named
from audit_sewn_order import incidence
from boundary_bundles import train_rows
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from local_choices import FROZEN
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from predict_tied_bundles import ALL, ARMS, plans
from propose_bundle_graphs import Search
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact

SPEC = Path("docs/matched-edits.md")


def vector(graph, keys):
    roster = frozenset(graph.nodes)
    counts = Counter(tuple(sorted(e)) for e in graph.edges())
    values = {(p,): 1 for p in roster} | dict(counts)
    if set(values) - set(keys):
        raise ValueError("Outside training keys")
    return np.array([values.get(k, 0) for k in keys]), (roster, counts)


def components(changes, keys):
    graph = nx.Graph()
    first = {}
    for j, _, _ in changes:
        graph.add_node(j)
        for p in keys[j]:
            if p in first:
                graph.add_edge(j, first[p])
            first[p] = j
    return [
        tuple(z for z in changes if z[0] in group)
        for group in nx.connected_components(graph)
    ]


def unit(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("Bad features")
    return x / lengths


class Gallery:
    def __init__(self, matrix, x):
        graphs, ids, counts = np.unique(
            matrix, axis=0, return_inverse=True, return_counts=True
        )
        self.keys = graphs
        self.count = counts
        self.table = {g.tobytes(): i for i, g in enumerate(graphs)}
        self.sums = np.zeros((len(graphs), x.shape[1]))
        np.add.at(self.sums, ids.reshape(-1), x)
        self.cache = {}

    def contrast(self, edit):
        if edit not in self.cache:
            pos, a, b = np.asarray(edit).T
            columns = self.keys[:, pos]
            left = np.where((columns == a).all(1))[0]
            right = np.where((columns == b).all(1))[0]

            def pool(side):
                return self.sums[side].sum(0) / self.count[side].sum()

            def balanced(side):
                return (self.sums[side] / self.count[side, None]).mean(0)

            match = []
            for i in left:
                item = self.keys[i].copy()
                item[pos] = b
                j = self.table.get(item.tobytes())
                if j is not None:
                    match.append((i, j))
            good, bad = np.array(match, dtype=int).reshape(-1, 2).T
            stats = {
                "contexts": len(match),
                "eligible": [int(self.count[s].sum()) for s in (left, right)],
                "paired": [int(self.count[s].sum()) for s in (good, bad)],
            }
            model = {}
            if len(left) and len(right):
                model["pooled"] = (pool(left), pool(right))
            if match:
                model["matched"] = (balanced(good), balanced(bad))
            self.cache[edit] = stats, model
        return self.cache[edit]

    def evaluate(self, edit, queries):
        stats, model = self.contrast(edit)
        out = dict(edit=[list(z) for z in edit], **stats)
        for k, (a, b) in model.items():
            out[k] = (
                ((queries - b) ** 2).sum(1) - ((queries - a) ** 2).sum(1)
            ).tolist()
        return out


def compare(plan, target, keys, dec, gallery, queries, prior):
    source = incidence(named(plan))
    pred, pg = vector(source, keys)
    actual, tg = vector(target, keys)
    tag = differing(tg, pg)
    miss = int(not nx.is_isomorphic(source, target))
    if (
        not np.array_equal(pred, dec.classes[dec.offsets[:-1] + plan["picks"]])
        or prior["miss"] != miss
        or prior["kind"] != tag
    ):
        raise ValueError("Graph mismatch")
    if not miss:
        return None
    changes = tuple(
        (int(j), int(actual[j]), int(pred[j])) for j in np.flatnonzero(actual != pred)
    )
    if not changes:
        raise ValueError("Missing edit")
    return {
        "kind": tag,
        "whole": [gallery.evaluate(changes, queries)],
        "parts": [gallery.evaluate(c, queries) for c in components(changes, keys)],
    }


def summary(cases):
    out = {
        "errors": len(cases),
        "terms": sum(len(c) for c in cases),
        "multi": sum(len(c) > 1 for c in cases),
    }
    for k in ("pooled", "matched"):
        eligible = [c for c in cases if all(k in z for z in c)]
        out[k] = len(eligible)
        for i, suffix in enumerate(("_win", "_shift")):
            win = [all(z[k][i] > 1e-10 for z in c) for c in eligible]
            out[k + suffix] = sum(win)
            if i == 0:
                aligned = win
            else:
                out[k + "_gain"] = sum(
                    a and not b for a, b in zip(aligned, win, strict=True)
                )
                out[k + "_loss"] = sum(
                    b and not a for a, b in zip(aligned, win, strict=True)
                )
    return out


def tables(rows, first):
    scores = []
    types = []
    for label, n in SUPPORT.items():
        g = [r for r in rows if label == "all" or r[label]]
        if not first and len(g) != n:
            raise ValueError("Changed denominator")
        if not g:
            continue
        for arm in ARMS:
            runs = []
            for seed in ALL:
                selected = [r["results"][arm + "_" + seed] for r in g]
                misses = [v for v in selected if v]
                runs.extend(misses)
                for view in ("whole", "parts"):
                    scores.append(
                        dict(
                            support=label,
                            arm=arm,
                            seed=seed,
                            n=len(g),
                            view=view,
                            **summary([v[view] for v in misses]),
                        )
                    )
            for k in ("roster", "partners", "multiplicity"):
                for view in ("whole", "parts"):
                    types.append(
                        dict(
                            support=label,
                            arm=arm,
                            kind=k,
                            n=len(g) * len(ALL),
                            view=view,
                            **summary([v[view] for v in runs if v["kind"] == k]),
                        )
                    )
    return {"matchededit_scores.csv": scores, "matchededit_types.csv": types}


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, q, val = backbone(features, data, serial, plain, "val")
    sources = {
        "typed_draw": "plan_typed_links",
        "typed_repeat_draw": "repeat_typed_draw",
        "realized_graphs": "audit_realized_graphs",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    prior = src["realized_graphs"][0]
    trained = root / "typed_fit/all/done.json"
    if not (
        cfg == val
        and cfg["paired"] == digest(paired / "paired.json") == prior["paired"]
        and digest(refs) == prior["refs"]
        and prior["fit"] == digest(trained)
        and tuple(hashes.values())[:2] == FROZEN == tuple(prior["sources"])
        and x.shape == (10000, 1440)
        and q.shape == (500, 1440)
    ):
        raise ValueError("Input drift")
    m = read(trained)
    keys, vocab, y, _ = train_rows(data, paired, cfg, 10000)
    if compact([keys, vocab]) != compact([m["keys"], m["vocab"]]):
        raise ValueError("Different menu")
    keys = list(map(tuple, keys))
    dec = Search(keys, vocab)
    gallery = Gallery(dec.classes[y.numpy()], unit(x.numpy().astype(float)))
    test = unit(q.numpy().astype(float))
    truth = cohort(paired, refs)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "inputs": hashes,
        "refs": prior["refs"],
        "paired": cfg["paired"],
        "fit": prior["fit"],
        "helpers": signature(
            (
                *sources.values(),
                "audit_sewn_order",
                "boundary_bundles",
                "grade_typed_links",
                "local_choices",
                "predict_tied_bundles",
                "propose_bundle_graphs",
                "score_coupled_images",
                "stitch_topology",
                "train_pair_readout",
                "marginal_draw",
            )
        ),
    }
    rows = []
    for rank in PILOT if first else range(1, 501):
        name = f"case_{rank:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        a, b, previous = [checked(root / k, f, rank) for k, (_, f) in src.items()]
        if b["input"] != ids["typed_draw"]:
            raise ValueError("Unpaired design")
        i = rank - 1
        target = incidence(structure(json.loads(truth[i]["geometry_text"])))
        results = {}
        cache = {}
        for k, v in plans(a, b).items():
            arm, s = k.rsplit("_", 1)
            prev = previous["runs"][s][arm]
            key = compact(
                [v["picks"], v["actions"], v["slots"], prev["miss"], prev["kind"]]
            )
            if key not in cache:
                cache[key] = compare(
                    v, target, keys, dec, gallery, test[[i, (i + 250) % 500]], prev
                )
            results[k] = cache[key]
        rows.append(
            dict(
                rank=rank,
                input=ids,
                results=results,
                **{k: previous[k] for k in ("unseen", "novel")},
            )
        )
    print("unique contrasts", len(gallery.cache), flush=True)
    out = root / "matched_edits"
    data = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
