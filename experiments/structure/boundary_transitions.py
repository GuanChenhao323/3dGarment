"""Shared command transitions on panel boundaries. Fit using training programs only."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from experiments.structure import recurring_structures as model
from sewable.gen.stitch_program import compact

STUDY = "boundary_transitions"
SPEC = Path("docs/boundary-transitions.md")
N = 98


def menu(keys, vocab, bank):
    result = {}
    h = 0
    for key, options in zip(keys, vocab, strict=True):
        for option in options:
            if option:
                if len(key) == 1:
                    result[h] = (key[0], tuple(option))
                else:
                    codes, _, counts = zip(*bank[h], strict=True)
                    ports = []
                    for (i, j, flag), cs in zip(
                        option, zip(*codes, strict=True), strict=True
                    ):
                        first = tuple(model.swap(c) if flag >= 2 else c for c in cs)
                        ports.append((key[0], i, first))
                        ports.append((key[1], j, tuple(map(model.swap, first))))
                    result[h] = (None, (ports, np.log(counts)))
            h += 1
    if h != len(bank):
        raise ValueError("Bad menu")
    return result


def layout(menu, selected):
    masks = {}
    nodes = {}
    borders = defaultdict(dict)
    for h in selected:
        if h not in menu:
            continue
        panel, opt = menu[h]
        if panel is not None:
            masks[panel] = opt
            continue
        ports, nodes[h] = opt
        for p, i, states in ports:
            if i in borders[p]:
                raise ValueError("Duplicate port")
            borders[p][i] = (h, states)
    if set(borders) - masks.keys():
        raise ValueError("Missing masks")
    edges = []
    for p, mask in masks.items():
        ids = [j for j, m in enumerate(mask) if m]
        if set(ids) != set(borders[p]):
            raise ValueError("Missing attachments")
        for i, j in zip(ids, ids[1:] + ids[:1], strict=True):
            a, x = borders[p][i]
            b, y = borders[p][j]
            if a != b:
                edges.append((a, b, x, y, 49 * int((i + 1) % len(mask) != j)))
    return nodes, edges


def conditionals(nodes, edges, actual):
    fields = defaultdict(list)
    for a, b, x, y, base in edges:
        fields[a].append(tuple(base + 7 * t + y[actual[b]] for t in x))
        fields[b].append(tuple(base + 7 * x[actual[a]] + t for t in y))
    for h, z in nodes.items():
        if len(z) > 1:
            yield (int(h), tuple(sorted(fields[h]))), int(actual[h])


def matrix(hist, bank):
    offsets = [0]
    labels = []
    freq = []
    ptr = [0]
    indices = []
    for (col, fields), counts in hist.items():
        for i, entry in enumerate(bank[col]):
            labels.append(counts[i])
            freq.append(entry[2])
            indices.extend(f[i] for f in fields)
            ptr.append(len(indices))
        offsets.append(len(labels))
    A = csr_matrix((np.ones(len(indices)), indices, ptr), shape=(len(labels), N))
    A.sum_duplicates()
    return A, np.log(freq), np.array(labels, dtype=float), np.array(offsets)


def objective(data):
    A, prior, y, ptr = data
    start = ptr[:-1]
    group = np.repeat(np.arange(len(start)), np.diff(ptr))
    counts = np.add.reduceat(y, start)

    def fg(w):
        z = A @ w + prior
        z -= np.maximum.reduceat(z, start)[group]
        p = np.exp(z)
        den = np.add.reduceat(p, start)
        loss = (counts @ np.log(den) - y @ z) / y.sum()
        grad = A.T @ (p * (counts / den)[group] - y) / y.sum()
        return loss + 5e-5 * (w @ w), grad + 1e-4 * w

    return fg


def fit(meta, keys, vocab, y, t):
    bank = meta["bank"]
    m = menu(keys, vocab, bank)
    starts = np.cumsum([0] + [max(1, len(e)) for e in bank])
    hist = defaultdict(Counter)
    total = 0
    for selected, typed in zip(y.numpy(), t.numpy(), strict=True):
        nodes, edges = layout(m, selected.tolist())
        total += len(edges)
        actual = dict(
            zip(selected.tolist(), (typed - starts[selected]).tolist(), strict=True)
        )
        for key, j in conditionals(nodes, edges, actual):
            hist[key][j] += 1
    n = sum(sum(c.values()) for c in hist.values())
    if n != meta["stats"]["ambiguous"]:
        raise ValueError("Incomplete labels")
    fg = objective(matrix(hist, bank))
    w = np.zeros(N)
    sol = minimize(
        fg,
        w,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "maxiter": 500, "ftol": 1e-12},
    )
    if not sol.success or not sol.fun <= fg(w)[0] or np.max(np.abs(sol.jac)) > 1e-5:
        raise ValueError("Failed optimization")
    return {
        "n": len(y),
        "terms": n,
        "transitions": total,
        "contexts": len(hist),
        "initial": float(fg(w)[0]),
        "loss": float(sol.fun),
        "weights": sol.x.tolist(),
    }


def stamp(data, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "training": digest(data / "protocol.json"),
        "paired": digest(paired / "paired.json"),
        "base": model.BASE,
        "model": digest(Path(model.__file__)),
        "trainer": digest(Path(model.train_typed_links.__file__)),
    }


def run(data, root, paired, first):
    private(root)
    torch.set_num_threads(1)
    d = root / STUDY
    part = "first" if first else "all"
    meta = model.original(root, part)
    cfg = read(data / "protocol.json")
    src = stamp(data, paired)
    if cfg["files"]["program.npy"] != digest(data / "program.npy") or meta["n"] != (
        128 if first else 10000
    ):
        raise ValueError("Different dataset")
    if not first and read(d / "first.json")["source"] != src:
        raise ValueError("Pilot changed")
    keys, vocab, y, offsets = model.train_rows(data, paired, cfg, meta["n"])
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, width, parent, targets, stats = model.refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if json.loads(json.dumps([keys, vocab, bank, width, parent.tolist(), stats])) != [
        meta[k] for k in ("keys", "vocab", "bank", "width", "parent", "stats")
    ]:
        raise ValueError("Mismatched bank")
    result = fit(meta, keys, vocab, y, targets["typed"])
    d.mkdir(exist_ok=True)
    dest = d / (part + ".json")
    record_json(dest, json.loads(compact({"source": src, **result})))
    print(part, digest(dest), {k: v for k, v in result.items() if k != "weights"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
