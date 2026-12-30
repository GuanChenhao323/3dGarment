"""Learn image-conditioned paired degrees on a forest of stitchable panels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from torch import nn

from experiments.structure import train_boundary_energy as original

reg = original.reg
SPEC = Path("docs/degree-forest.md")
STUDY = "degree_forest_fit"


def check(ok):
    if not ok:
        raise ValueError("Inconsistent degree forest")


def degree(v):
    return sum(v) if v else -1


def labels(keys, vocab, y):
    names = {k[0]: i for i, k in enumerate(keys) if len(k) == 1}
    check(list(names.values()) == list(range(len(names))))
    states = []
    columns = []
    pos = 0
    for i in range(len(names)):
        raw = [degree(v) for v in vocab[i]]
        levels = sorted(set(raw))
        ix = y[:, i] - pos
        check(ix.min() >= 0 and ix.max() < len(raw))
        columns.append(np.asarray([levels.index(a) for a in raw])[ix])
        pos += len(raw)
        states.append(levels)
    return names, states, np.stack(columns, axis=1)


def mutual(table):
    p = table / table.sum()
    ref = p.sum(0)[None, :] * p.sum(1)[:, None]
    m = p > 0
    return float((p[m] * np.log(p[m] / ref[m])).sum())


def tree(keys, vocab, y):
    names, states, v = labels(keys, vocab, y)
    ranks = []
    for k in keys:
        if len(k) != 2 or k[0] == k[1]:
            continue
        i, j = sorted(names[p] for p in k)
        x, y = len(states[i]), len(states[j])
        c = np.bincount(v[:, i] * y + v[:, j], minlength=x * y).reshape(x, y)
        value = mutual(c)
        if value > 1e-12:
            ranks.append((-value, i, j))
    parent = list(range(len(names)))

    def root(i):
        while i != parent[i]:
            i = parent[i]
        return i

    forest = []
    target = []
    for neg, i, j in sorted(ranks):
        a, b = root(i), root(j)
        if a == b:
            continue
        parent[b] = a
        forest.append([i, j])
        target.append(v[:, i] * len(states[j]) + v[:, j])
    check(bool(forest))
    return {
        "states": states,
        "edges": forest,
        "candidates": len(ranks),
    }, torch.from_numpy(np.stack(target, axis=1)).long()


def sizes(graph):
    return [
        (len(graph["states"][i]), len(graph["states"][j])) for i, j in graph["edges"]
    ]


def network(dim, widths):
    return nn.Sequential(
        nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, sum(widths))
    )


def loss(z, target, widths):
    return sum(
        nn.functional.cross_entropy(a, b)
        for a, b in zip(z.split(widths, dim=1), target.unbind(1), strict=True)
    )


def kernels(net, x, widths):
    net.eval()
    with torch.no_grad():
        for batch in x.split(128):
            blocks = net(batch).double().split(widths, dim=1)
            yield torch.cat(
                [0.99 * torch.softmax(z, 1) + 0.01 / z.shape[1] for z in blocks], 1
            ).numpy()


def stamp(root, features, tower, cells, cfg):
    return {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "original": original.stamp(root, features, tower, cells, cfg),
        "joint": digest(root / original.STUDY / "all/done.json"),
        "paired": cfg["paired"],
    }


def run(features, data, serial, plain, paired, root, tower, cells, first, replay):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    tag = stamp(root, features, tower, cells, cfg)
    check(tag["paired"] == digest(paired / "paired.json"))
    if not replay:
        record_json(out / "protocol.json", tag)
    check(read(out / "protocol.json") == tag)
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        check(
            pilot["source"] == h
            and pilot["n"] == 128
            and digest(out / "first/head.pt") == pilot["hash"]
        )
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    n = 128 if first else 10000
    ref = read(root / original.STUDY / folder.name / "done.json")
    check(ref["n"] == n and len(ref["orders"]) == (2 if first else 18))
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, n)
    x, state = reg.visual(features, tower, cells, "train", n)
    old = root / "regional_fit" / folder.name
    m = read(old / "done.json")
    check(reg.compact([keys, vocab]) == reg.compact([m["keys"], m["vocab"]]))
    for k, v in state.items():
        check(
            m["state"][k] == digest(old / (k + ".npy"))
            and np.array_equal(v, np.load(old / (k + ".npy"), allow_pickle=False))
        )
    graph, target = tree(keys, vocab, y.numpy())
    widths = [a * b for a, b in sizes(graph)]
    torch.manual_seed(1212)
    net = network(x.shape[1], widths)
    initial = reg.parameters(net)
    count = sum(p.numel() for p in net.parameters())
    print(n, len(graph["states"]), len(widths), sum(widths), count, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(ref["orders"]), eta_min=0.0003
    )
    hist = []
    for epoch, order in enumerate(ref["orders"]):
        batches = reg.batches(offsets, epoch)
        check(reg.order_hash(batches) == order)
        total = 0.0
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            val = loss(net(x[idx]), target[idx], widths)
            val.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(val.detach()) * len(idx)
        sched.step()
        hist.append(total / n)
        print(epoch + 1, hist[-1], flush=True)
    mean = sum(v.sum(0) for v in kernels(net, x, widths)) / n
    check(np.isfinite(mean).all() and mean.min() > 0)
    path = folder / "head.pt"
    if not replay:
        check(not path.exists())
        temp = path.with_suffix(".pending")
        try:
            with temp.open("xb") as f:
                torch.save(net.state_dict(), f)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    result = {
        "source": h,
        "n": n,
        "dim": x.shape[1],
        "orders": ref["orders"],
        "graph": graph,
        "parameters": count,
        "initial": initial,
        "weights": reg.parameters(net),
        "loss": hist,
        "mean": mean.tolist(),
        "hash": digest(path),
    }
    if not replay:
        record_json(folder / "done.json", result)
    check(read(folder / "done.json") == result)
    print("verified", digest(folder / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in original.height.ARGS:
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
