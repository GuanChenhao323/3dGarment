"""Decode complete operation vectors over a training-derived dependence forest."""

import argparse
import itertools
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_bundle_axis import SOURCES, addresses
from predict_stitch_program import digest, read, record_json
from repeat_typed_grade import ALL
from seam_fragments import signature
from train_typed_links import Slots, backbone, label_row, protocol

from sewable.gen.stitch_program import compact

METHODS = ("original", "forest", "shift", "prior")


def link(counts):
    n = counts.sum()
    if n < 32:
        return None
    p = counts / n
    independent = np.outer(p.sum(1), p.sum(0))
    dof = (np.count_nonzero(p.sum(1)) - 1) * (np.count_nonzero(p.sum(0)) - 1)
    if not dof:
        return None
    ratio = np.divide(p, independent, out=np.ones_like(p), where=independent > 0)
    keep = p > 0
    score = (p[keep] * np.log(ratio[keep])).sum() - dof * math.log(n) / (2 * n)
    if score <= 0:
        return None
    return float(score), np.log((n * ratio + 4) / (n + 4))


def train(data, paired, cfg, bank, n):
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    labels = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
    if n == 10000 and compact([keys, vocab]) != compact([bank["keys"], bank["vocab"]]):
        raise ValueError("Changed vocabulary")
    entries = bank["bank"]
    loc = {
        (tuple(k), compact(option)): int(start + j)
        for k, options, start in zip(
            bank["keys"],
            bank["vocab"],
            np.cumsum([0] + list(map(len, bank["vocab"])))[:-1],
            strict=True,
        )
        if len(k) == 2
        for j, option in enumerate(options)
        if j
    }
    index = {k: i for i, k in enumerate(keys)}
    codes = {
        (h, tuple(t)): j for h, e in enumerate(entries) for j, (t, _, _) in enumerate(e)
    }
    local = y.numpy() - np.cumsum([0] + list(map(len, vocab)))[:-1]
    seen = Counter()
    joint = {}
    for i, (a, b) in enumerate(itertools.pairwise(offsets)):
        selected = [v[j] for v, j in zip(vocab, local[i], strict=True)]
        nodes = []
        for k, t, _ in label_row(keys, selected, tokens[a:b], labels[a:b]):
            h = loc[k, compact(selected[index[k]])]
            j = codes[h, t]
            seen[h, j] += 1
            if len(entries[h]) > 1:
                nodes.append((h, j))
        for (h, j), (q, r) in itertools.combinations(sorted(nodes), 2):
            if (h, q) not in joint:
                joint[h, q] = np.zeros((len(entries[h]), len(entries[q])), dtype=int)
            joint[h, q][j, r] += 1
    if n == 10000 and seen != {
        (h, j): c for h, e in enumerate(entries) for j, (_, _, c) in enumerate(e)
    }:
        raise ValueError("Training frequencies differ")
    return [
        [h, q, counts.tolist()]
        for (h, q), counts in sorted(joint.items())
        if link(counts) is not None
    ]


def forest(nodes, edges):
    groups = {i: i for i in nodes}
    result = {}
    options = [
        (-edges[i, j][0], i, j)
        for i, j in itertools.combinations(sorted(nodes), 2)
        if (i, j) in edges
    ]
    for _, i, j in sorted(options):
        a, b = groups[i], groups[j]
        if a != b:
            result[i, j] = edges[i, j][1]
            groups = {k: a if v == b else v for k, v in groups.items()}
    return result


def maximize(unary, links):
    adj = {i: {} for i in unary}
    for (i, j), val in links.items():
        adj[i][j] = val
        adj[j][i] = val.T
    answer = {}
    for start in sorted(adj):
        if start in answer:
            continue
        parent = {start: None}
        order = [start]
        for i in order:
            for j in sorted(adj[i]):
                if j == parent[i]:
                    continue
                if j in parent:
                    raise ValueError("Not a tree")
                parent[j] = i
                order.append(j)
        scores = {i: unary[i].copy() for i in order}
        choices = {}
        for i in order[:0:-1]:
            j = parent[i]
            v = scores[i][:, None] + adj[i][j]
            choices[i] = v.argmax(0)
            scores[j] += v.max(0)
        answer[start] = int(scores[start].argmax())
        for i in order[1:]:
            answer[i] = int(choices[i][answer[parent[i]]])
        if math.prod(len(unary[i]) for i in order) <= 256:

            def energy(x, order=order, adj=adj):
                return sum(
                    unary[i][x[i]]
                    + sum(w[x[i], x[j]] for j, w in adj[i].items() if i < j)
                    for i in order
                )

            best = max(
                energy(dict(zip(order, r, strict=True)))
                for r in itertools.product(*(range(len(unary[i])) for i in order))
            )
            if abs(best - energy(answer)) > 1e-8:
                raise ValueError("Suboptimal assignment")
    return answer


def predict(v, bank, edges, z, shift):
    slots = addresses(v, bank)
    entries = bank["bank"]
    starts = np.cumsum([0] + [max(len(e), 1) for e in entries])
    if starts[-1] != len(z):
        raise ValueError("Wrong logits")
    old = {h: j for h, j, _ in slots}
    nodes = {h for h in old if len(entries[h]) > 1}
    tree = forest(nodes, edges)

    def unary(x):
        return {h: x[starts[h] : starts[h + 1]].astype(float) for h in nodes}

    prior = {h: np.log([c for _, _, c in entries[h]]) for h in nodes}
    base = unary(z)
    if maximize(base, {}) != {h: old[h] for h in nodes}:
        raise ValueError("Changed original")
    choices = [
        old,
        *({**old, **maximize(u, tree)} for u in (base, unary(shift), prior)),
    ]
    return {
        "links": [list(k) for k in tree],
        "nodes": len(nodes),
        "choices": {
            m: [choice[h] for h, _, _ in slots]
            for m, choice in zip(METHODS, choices, strict=True)
        },
    }


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    base = root / "typed_fit/all"
    repeat = root / "typed_repeats/all"
    bank = read(base / "done.json")
    extra = read(repeat / "done.json")
    if not (
        protocol(data, plain, cfg) == read(base.parent / "protocol.json")
        and bank["source"] == digest(base.parent / "protocol.json")
        and digest(data / "program.npy")
        == read(data / "protocol.json")["files"]["program.npy"]
        and src["typed_draw"][0]["fit"] == digest(base / "done.json")
        and src["typed_repeat_draw"][0]["baseline"]
        == digest(root / "typed_draw/all/done.json")
        and extra["source"] == digest(repeat.parent / "protocol.json")
        and len(x) == 500
    ):
        raise ValueError("Different sources")
    z = {}
    for s in ALL:
        p = base / "typed.pt" if s == ALL[0] else repeat / (s + "_typed.pt")
        expected = (
            bank["fits"]["typed"]["hash"]
            if s == ALL[0]
            else extra["fits"][s + "_typed"]["weights"]
        )
        if digest(p) != expected:
            raise ValueError("Different model")
        net = Slots(x.size(1), [range(w) for w in bank["width"]])
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        net.eval()
        z[s] = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
        if not np.isfinite(z[s]).all():
            raise ValueError("Nonfinite score")
    out = root / "forest_draw"
    out.mkdir(exist_ok=True)
    fit = out / "links.json"
    if first or published:
        pilot = train(data, paired, cfg, bank, 128)
        print("pilot links", len(pilot), flush=True)
        raw = train(data, paired, cfg, bank, 10000)
        if first:
            record_json(fit, raw)
        if read(fit) != raw:
            raise ValueError("Fit changed")
    edges = {(i, j): link(np.array(w)) for i, j, w in read(fit)}
    print("full links", len(edges), flush=True)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *SOURCES.values(),
                "predict_bundle_axis",
                "boundary_bundles",
                "train_typed_links",
                "train_pair_readout",
                "marginal_draw",
            )
        ),
        "spec": digest(Path("docs/bundle-forest.md")),
        "paired": cfg["paired"],
        "origin": {k: digest(root / k / "all/done.json") for k in src},
        "fit": digest(fit),
        "base": digest(base / "done.json"),
        "extra": digest(repeat / "done.json"),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        a, b = (checked(root / k, f, i) for k, (_, f) in src.items())
        if b["input"] != sig["typed_draw"]:
            raise ValueError("Unpaired predictions")
        runs = {
            s: predict(
                (a["plans"] if s == ALL[0] else b["plans"][s])["typed"],
                bank,
                edges,
                z[s][i - 1],
                z[s][i % 500],
            )
            for s in ALL
        }
        rows.append({"rank": i, "input": sig, "runs": runs})
    part = "first" if first else "all"
    if not published:
        seal(out, meta, rows, first)
    old, idx = inputs(out, part, Path(__file__).stem)
    if old != meta:
        raise ValueError("Changed setup")
    for r in rows:
        if checked(out, idx, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed decisions")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
