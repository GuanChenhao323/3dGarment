"""Image-to-contour contrast on training graphs, then blind frozen-beam selection."""

import argparse
import hashlib
from collections import Counter
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from beam_prefix import choices
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from stitch_topology import contour_key
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED
from train_pair_readout import backbone

MODES = ("mean", "image", "shuffled", "shift")
WIDTH = 4096


def words(graph):
    sizes, seams = graph
    mate = {}
    for a, b, f in seams:
        if a in mate or b in mate or a == b:
            raise ValueError("Repeated address")
        mate[a] = (b, int(f))
        mate[b] = (a, int(f))

    def start(v):
        if v not in mate:
            return (sizes[v[0]], -1, 0)
        w, f = mate[v]
        return (sizes[v[0]], f, int(v[0] == w[0]))

    color = {(p, i): start((p, i)) for p, n in sizes.items() for i in range(n)}
    out = [Counter({("panels", len(sizes)): 1, ("seams", len(seams)): 1})]
    for k in range(3):
        out.append(Counter((k, c) for c in color.values()))
        if k == 2:
            break
        color = {
            v: (
                color[p, (i - 1) % sizes[p]],
                c,
                color[p, (i + 1) % sizes[p]],
                color[mate[v][0]] if v in mate else (),
            )
            for v, c in color.items()
            for p, i in [v]
        }
    return out


def encode(bags, index):
    z = torch.zeros((len(bags), len(index)))
    for i, bag in enumerate(bags):
        for group in bag:
            total = sum(group.values())
            for k, v in group.items():
                if k in index:
                    z[i, index[k]] = (v / total) ** 0.5
    return z


def learn_vocab(data, n):
    f = data / "shapes.npz"
    if digest(f) != read(data / "protocol.json")["files"][f.name]:
        raise ValueError("Training archive")
    with np.load(f, allow_pickle=False) as t:
        offsets = t["offsets"]
        tokens = t["steps"][:, 0]
    if len(offsets) != 10001 or offsets[0] or offsets[-1] != len(tokens):
        raise ValueError("Offsets")

    @lru_cache(None)
    def parts(seq):
        g = shape(list(seq))
        return words(g), contour_key(*g)

    labels = {}
    bags = []
    ids = []
    freq = Counter()
    for a, b in pairwise(offsets[: n + 1]):
        bag, graph = parts(tuple(tokens[a:b].tolist()))
        bags.append(bag)
        ids.append(labels.setdefault(graph, len(labels)))
        for group in bag:
            freq.update(group.keys())
    vocab = {k: j for j, (k, _) in enumerate(freq.most_common(WIDTH))}
    return vocab, encode(bags, vocab), torch.tensor(ids)


def encoder(d):
    return nn.Sequential(
        nn.Linear(d, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 96)
    )


def objective(logits, ids):
    same = ids[:, None] == ids[None, :]
    target = same / same.sum(1, keepdim=True)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def fit(x, z, ids, shuffle, epochs, path):
    torch.manual_seed(SEED)
    nets = nn.ModuleList([encoder(m.size(1)) for m in (x, z)])
    if shuffle:
        x = x[np.random.default_rng(SEED + 100).permutation(len(x))]
    opt = torch.optim.AdamW(nets.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        val = 0.0
        for ix in torch.randperm(
            len(x), generator=torch.Generator().manual_seed(SEED + epoch)
        ).split(128):
            a, b = [
                F.normalize(net(m[ix])) for net, m in zip(nets, (x, z), strict=True)
            ]
            loss = objective(a @ b.T / 0.07, ids[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(nets.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            val += float(loss.detach()) * len(ix)
        schedule.step()
        history.append(val / len(x))
        print(
            "shuffled" if shuffle else "image",
            epoch + 1,
            round(history[-1], 5),
            flush=True,
        )
    with path.open("xb") as f:
        torch.save(nets.state_dict(), f)
    return nets.eval(), {"weights": digest(path), "loss": history}


def choose(beam, scores):
    if not beam:
        return None
    if len(scores) != len(beam) or not np.isfinite(scores).all():
        raise ValueError("Invalid score")
    return max(
        range(len(beam)),
        key=lambda i: (scores[i], beam[i]["logp"] / len(beam[i]["actions"])),
    )


@torch.no_grad()
def predict(nets, index, x, rows):
    rank = [{} for _ in rows]
    z = encode([words(shape(t["actions"])) for r in rows for t in r["beam"]], index)
    for arm in MODES[1:]:
        image, graph = nets["image" if arm == "shift" else arm]
        y = x.roll(len(x) // 2, 0) if arm == "shift" else x
        a = F.normalize(image(y))
        b = F.normalize(graph(z))
        j = 0
        for i, r in enumerate(rows):
            k = j + len(r["beam"])
            rank[i][arm] = (b[j:k] @ a[i]).tolist()
            j = k
        if j != len(z):
            raise ValueError("Dropped candidate")
    return rank


def run(features, data, serial, plain, draw, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, u, dev = backbone(features, data, serial, plain, "val")
    meta = read(draw / "protocol.json")
    src = read(draw / "all/done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg != dev
        or cfg["pilot"]
        or len(x) != 10000
        or len(u) != 500
        or meta["weights"][0] != digest(plain / "done.json")
        or cfg["paired"] != meta["paired"]
        or src["source"] != digest(draw / "protocol.json")
        or meta["helpers"] != signature(meta["helpers"])
    ):
        raise ValueError("Different inputs")
    part = "first" if first else "all"
    root = out / part
    root.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(draw / "all/done.json"),
            "paired": cfg["paired"],
            "data": digest(data / "protocol.json"),
            "plain": digest(plain / "done.json"),
            "seed": SEED,
            "helpers": signature(
                (
                    "train_pair_readout",
                    "score_anonymous_beam",
                    "stitch_topology",
                    "beam_prefix",
                    "draw_role_amount",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != stamp:
        raise ValueError("Pilot drift")
    n, k = (128, 8) if first else (10000, 500 - SIZE)
    index, z, ids = learn_vocab(data, n)
    print("training", n, len(index), len(ids.unique()), flush=True)
    nets = {}
    proof = {}
    for mode in ("image", "shuffled"):
        nets[mode], proof[mode] = fit(
            x[:n], z, ids, mode == "shuffled", 2 if first else 18, root / (mode + ".pt")
        )
    record_json(
        root / "fit.json",
        {
            "n": n,
            "classes": len(ids.unique()),
            "vocabulary": hashlib.sha256(repr(list(index)).encode()).hexdigest(),
            "models": proof,
        },
    )
    rows = [checked(draw, src["files"], i) for i in range(SIZE + 1, SIZE + k + 1)]
    scores = predict(nets, index, u[SIZE : SIZE + k], rows)
    files = {part + "/fit.json": digest(root / "fit.json")}
    for r, s in zip(rows, scores, strict=True):
        name = f"case_{r['rank']:03d}.json"
        selections = {
            "mean": choices(r["beam"])["mean"],
            **{arm: choose(r["beam"], v) for arm, v in s.items()},
        }
        if selections["mean"] != r["pick"]:
            raise ValueError("Original ranking")
        path = root / name
        record_json(
            path,
            {
                "rank": r["rank"],
                "source": stamp,
                "input": src["files"][name],
                "scores": s,
                "picks": selections,
            },
        )
        files[name] = digest(path)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
