"""Learn links between gather parameters using only directed incidence and boundary order."""

import argparse
import json
from collections import Counter
from itertools import combinations, islice
from pathlib import Path
from statistics import median

import numpy as np
import torch
from gather_parameter_groups import grouping
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import structure
from torch import nn

from sewable.gen.train import target_of

CUTS = {"half": 0.5, "strict": 0.95, "high": 0.99}
SEED = 1212


def features(obj, codes):
    sizes, links = structure(obj)
    mates = {}
    roles = {}
    gathers = []
    near = {p: set() for p in sizes}
    for (u, v, f), code in zip(links, codes, strict=True):
        if u in mates or v in mates or u == v:
            raise ValueError("Repeated endpoint")
        mates[u] = v, f
        mates[v] = u, f
        near[u[0]].add(v[0])
        near[v[0]].add(u[0])
        if code and code[0] == "gather":
            if code[1] not in (0, 1):
                raise ValueError("Unknown donor")
            a, b = (v, u) if code[1] else (u, v)
            roles[a], roles[b] = 2, 3
            gathers.append((a, b, f))
    edges = [(p, j) for p, n in sizes.items() for j in range(n)]
    if not mates.keys() <= set(edges):
        raise ValueError("Unknown edge")
    initial = {
        e: (roles.get(e, 1), int(mates[e][1]), int(e[0] == mates[e][0][0]))
        if e in mates
        else (0, 0, 0)
        for e in edges
    }
    colors = [initial]
    for _ in range(4):
        prev = colors[-1]
        vocabulary = {}
        now = {}
        for p, j in edges:
            key = (
                prev[p, j],
                prev[p, (j - 1) % sizes[p]],
                prev[p, (j + 1) % sizes[p]],
                prev[mates[p, j][0]] if (p, j) in mates else None,
            )
            now[p, j] = vocabulary.setdefault(key, len(vocabulary))
        colors.append(now)
    summary = {}
    for p, n in sizes.items():
        c = Counter(initial[p, j][0] for j in range(n))
        summary[p] = (n, len(near[p]), *(c[k] for k in range(4)))

    def compare(a, b):
        p, i = a
        q, j = b
        same = p == q
        d = min((i - j) % sizes[p], (j - i) % sizes[p]) if same else 0
        out = [same, d == 1, d == 2, d >= 3, p in near[q], bool(near[p] & near[q])]
        out.extend(z[a] == z[b] for z in colors)
        for x, y in zip(summary[p], summary[q], strict=True):
            out.extend((x == y, min(x, y) / 8, max(x, y) / 8))
        return out

    data = []
    for (a, b, f), (u, v, g) in combinations(gathers, 2):
        x = [
            f == g,
            f + g,
            (a[0] == v[0]) + (b[0] == u[0]),
            (a[0] == b[0]) + (u[0] == v[0]),
        ]
        x.extend(compare(a, u))
        x.extend(compare(b, v))
        data.append(x)
    return [(a[0], b[0]) for a, b, _ in gathers], np.asarray(
        data, dtype=np.float32
    ).reshape(-1, 62)


def bind(n, prob, threshold):
    """Equal closed neighborhoods form cliques, independent of input sequence order."""
    if len(prob) != n * (n - 1) // 2:
        raise ValueError("Missing edge probability")
    friends = [{i} for i in range(n)]
    for (a, b), v in zip(combinations(range(n), 2), prob, strict=True):
        if not 0 <= v <= 1:
            raise ValueError("Invalid probability")
        if v >= threshold:
            friends[a].add(b)
            friends[b].add(a)
    return [frozenset(x) for x in friends]


def compile_plan(codes, labels):
    slots = []
    groups = {}
    index = []
    it = iter(labels)
    for t in codes:
        if not t or t[0] != "gather":
            slots.append(t)
            continue
        key = next(it)
        j = groups.setdefault(key, len(groups))
        if j == len(index):
            index.append([])
        index[j].append(t[2])
        slots.append(["gather", t[1], j])
    if len(labels) != sum(map(len, index)):
        raise ValueError("Excess bindings")
    return {"slots": slots, "values": [median(x) for x in index]}


def resolve(plan):
    return [
        [t[0], t[1], plan["values"][t[2]]] if t and t[0] == "gather" else t
        for t in plan["slots"]
    ]


def network():
    return nn.Sequential(
        nn.Linear(62, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
    )


@torch.no_grad()
def propose(net, obj, codes):
    edges, x = features(obj, codes)
    prob = net(torch.from_numpy(x)).flatten().sigmoid().tolist()
    result = {
        k: compile_plan(codes, bind(len(edges), prob, v)) for k, v in CUTS.items()
    }
    for k in ("independent", "donor", "pair", "garment", "bipartite"):
        result[k] = compile_plan(codes, grouping(edges, k))
    if resolve(result["independent"]) != codes:
        raise ValueError("Broken round trip")
    return result


def train(paired, out, small):
    path = paired / "program.train.jsonl"
    meta = read(paired / "paired.json")
    n = 128 if small else 10000
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and meta["train"]["program"]["sha256"] == digest(path)
        and meta["sizes"]["train"] == 10000
    ):
        raise ValueError("Bad training source")
    if not small:
        done = read(out / "small/done.json")
        if done["script"] != digest(Path(__file__)) or done["train"] != digest(path):
            raise ValueError("Pilot mismatch")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    folder = out / ("small" if small else "all")
    folder.mkdir(parents=True, exist_ok=False)
    X = []
    Y = []
    with path.open() as src:
        for i, line in enumerate(islice(src, n), 1):
            rec = json.loads(line)
            if rec["split"] != "train":
                raise ValueError("Development input")
            obj = json.loads(target_of(rec))
            codes = obj.pop("relations")
            y = [s[2] for s in codes if s and s[0] == "gather"]
            if len(y) >= 2:
                X.append(features(obj, codes)[1])
                Y.extend(int(a == b) for a, b in combinations(y, 2))
            if i % 2000 == 0:
                print(i, len(Y), flush=True)
    if i != n or not Y:
        raise ValueError("Short archive")
    x = torch.from_numpy(np.concatenate(X))
    y = torch.tensor(Y, dtype=torch.float32)
    if len(x) != len(y) or not torch.isfinite(x).all():
        raise ValueError("Feature mismatch")
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    epochs = 2 if small else 16
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        loss_sum = 0
        for ids in torch.randperm(len(y)).split(1024):
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[ids]).flatten(), y[ids]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            loss_sum += float(loss.detach()) * len(ids)
        history.append(loss_sum / len(y))
        print(epoch + 1, history[-1], flush=True)
        decay.step()
    torch.save(net.state_dict(), folder / "weights.pt")
    record_json(
        folder / "done.json",
        {
            "script": digest(Path(__file__)),
            "train": digest(path),
            "paired": digest(paired / "paired.json"),
            "helpers": signature(("gather_parameter_groups", "stitch_topology")),
            "n": n,
            "pairs": len(y),
            "ties": sum(Y),
            "weights": digest(folder / "weights.pt"),
            "history": history,
        },
    )


def load(folder, paired):
    done = read(folder / "all/done.json")
    path = folder / "all/weights.pt"
    if not (
        done["script"] == digest(Path(__file__))
        and done["paired"] == digest(paired / "paired.json")
        and done["helpers"] == signature(done["helpers"])
        and done["weights"] == digest(path)
        and len(done["history"]) == 16
        and done["n"] == 10000
    ):
        raise ValueError("Different training run")
    net = network()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--small", action="store_true")
    train(**vars(ap.parse_args()))
