"""Train equivariant role corrections with same-layout image swaps."""

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import train_signed_feed as feed
from torch import nn
from torch.nn import functional as F

from experiments.structure import predict_neural_gather_count as src

old = src.old
model = src.model
STUDY = "fit_paired_roles"
SPEC = Path("docs/paired-role-training.md")
ARMS = ("ce", "independent", "paired")


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(nn.Linear(1440, 16), nn.SiLU())
        self.change = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.change[-1].weight)
        nn.init.zeros_(self.change[-1].bias)

    def forward(self, h, base, images, owner):
        v = self.image(images)[owner].unsqueeze(1).expand(-1, 2, -1)
        a = self.change(torch.cat((h, v), dim=-1))
        return base + torch.cat((a[:, :, 0].mean(1, keepdim=True), a[:, :, 1]), 1)


def peer_sets(streams, labels):
    groups = defaultdict(list)
    for i, key in enumerate(streams):
        groups[key].append(i)
    options = [[] for _ in streams]
    for group in groups.values():
        for i in group:
            options[i] = [j for j in group if labels[i] != labels[j]]
    return options, len(groups)


def contributions(logits, y, other, idx, n):
    own = logits.gather(1, y[:, None]).squeeze(1)
    alt = logits.gather(1, other[:, None]).squeeze(1)

    def total(x):
        return x.new_zeros(n).index_add_(0, idx, x)

    count = total((y != other).to(own.dtype))
    advantage = total(own - alt) / count.clamp_min(1)
    ce = total(F.cross_entropy(logits, y, reduction="none")) / total(
        torch.ones_like(own)
    )
    return advantage, count > 0, ce


def penalty(u, v, valid):
    return (
        torch.stack(
            (
                torch.zeros_like(u),
                (F.softplus(-u) + F.softplus(-v)) / 2,
                F.softplus(-(u + v) / 2),
            ),
            1,
        )
        * valid[:, None]
    )


def batch_loss(logits, y, idx, n):
    # First half contains the anchors. The peer rows have exactly the same addresses.
    a, b = logits.chunk(2)
    i, j = y.chunk(2)
    u, valid, ce = contributions(a, i, j, idx, n)
    v, _, _ = contributions(b, j, i, idx, n)
    return ce.mean(), penalty(u, v, valid).mean(0), int(valid.sum())


@torch.no_grad()
def build(net, x, cfg, data, relations, plain, trained, small):
    reader = feed.load(trained, cfg, plain, relations)["separate"]
    offsets, rows = feed.prepare(net, x, feed.heads(relations, plain, cfg), data, small)
    n = 128 if small else 10000
    if len(rows) != n:
        raise ValueError("Record count")
    with np.load(data / "shapes.npz", allow_pickle=False) as file:
        actions = file["steps"][:, 0]
        if not np.array_equal(offsets, file["offsets"][: n + 1]):
            raise ValueError("Action offsets")
    hidden = []
    logits = []
    labels = []
    streams = []
    for i, (a, _, idx, _, _, y) in enumerate(rows):
        state = feed.directions(a, idx)
        h = reader.layer[:-1](state)
        z = reader(state)[0]
        roles, _ = feed.encode_label(y[:, 1])
        if (
            h.shape != (len(roles), 2, 64)
            or z.shape != (len(roles), 3)
            or not len(roles)
        ):
            raise ValueError("Missing roles")
        hidden.append(h)
        logits.append(z)
        labels.append(roles)
        streams.append(actions[offsets[i] : offsets[i + 1]].tobytes())
    peers, m = peer_sets(streams, [v.numpy().tobytes() for v in labels])
    ids = torch.tensor([0] + [len(v) for v in labels]).cumsum(0)
    roles = torch.cat(labels)
    support = (m, sum(bool(g) for g in peers), len(roles), int((roles > 0).sum()))
    if support != ((118, 9, 3971, 788) if small else (4154, 4686, 301662, 55096)):
        raise ValueError(f"Support drift {support}")
    print("support", support, flush=True)
    return torch.cat(hidden), torch.cat(logits), roles, ids, peers


def batch(ids, partners, offsets):
    selected = torch.cat((ids, partners[ids]))
    lengths = offsets[selected + 1] - offsets[selected]
    a, b = lengths.chunk(2)
    if not torch.equal(a, b):
        raise ValueError("Unequal streams")
    owner = torch.arange(len(ids)).repeat_interleave(a)
    local = torch.arange(len(owner)) - (a.cumsum(0) - a)[owner]
    index = (offsets[selected].reshape(2, -1)[:, owner] + local).flatten()
    return selected, index, owner


def fit(arm, cache, x, epochs):
    features, base, labels, offsets, peers = cache
    torch.manual_seed(1212)
    rng = random.Random(1212)
    gen = torch.Generator().manual_seed(1212)
    head = Correction()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        partners = torch.tensor(
            [rng.choice(opts) if opts else i for i, opts in enumerate(peers)]
        )
        tally = torch.zeros(4, dtype=torch.float64)
        count = 0
        for ids in torch.randperm(len(peers), generator=gen).split(64):
            selected, index, owner = batch(ids, partners, offsets)
            both = torch.cat((owner, owner + len(ids)))
            z = head(features[index], base[index], x[selected], both)
            ce, extra, valid = batch_loss(z, labels[index], owner, len(ids))
            loss = ce + 0.25 * extra[ARMS.index(arm)]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tally += len(ids) * torch.cat((ce.detach()[None], extra.detach()))
            count += valid
        if count != sum(bool(g) for g in peers):
            raise ValueError("Changed pair count")
        sched.step()
        history.append(
            {"epoch": epoch + 1, "pairs": count, "means": (tally / len(peers)).tolist()}
        )
        print(arm, history[-1], flush=True)
    return head.state_dict(), history


def run(features_path, data, serial, plain, relations, trained, root, small):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = feed.backbone(features_path, data, serial, plain, "train")
    out = root / STUDY / ("small" if small else "full")
    tag = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "small": small,
        "paired": cfg["paired"],
        "weights": [old.digest(p / "done.json") for p in (plain, relations, trained)],
        "modules": [old.digest(Path(m.__file__)) for m in (feed, src, old)],
        "helpers": feed.helpers(),
        "data": old.digest(data / "protocol.json"),
    }
    if not small:
        pilot = out.parent / "small"
        prev = old.read(pilot / "protocol.json")
        if prev != {**tag, "small": True} or old.read(pilot / "replay.json") != {
            "verified": old.digest(pilot / "done.json")
        }:
            raise ValueError("Pilot drift")
        tag["pilot"] = old.digest(pilot / "done.json")
    out.mkdir(parents=True, exist_ok=True)
    old.record_json(out / "protocol.json", tag)
    cache = build(net, x, cfg, data, relations, plain, trained, small)
    if x.shape != (10000, 1440):
        raise ValueError("Visual shape")
    replay = (out / "done.json").exists()
    weights = {}
    history = {}
    for key in ARMS:
        values, history[key] = fit(key, cache, x.float(), 2 if small else 12)
        path = out / (key + ".pt")
        if path.exists():
            stored = torch.load(path, map_location="cpu", weights_only=True)
            if set(values) != set(stored) or not all(
                torch.equal(w, stored[k]) for k, w in values.items()
            ):
                raise ValueError("Fit replay failed")
        elif replay:
            raise ValueError("Missing weights")
        else:
            torch.save(values, path)
        weights[key] = old.digest(path)
    old.record_json(
        out / "done.json",
        {
            "source": old.digest(out / "protocol.json"),
            "weights": weights,
            "history": history,
        },
    )
    receipt = old.digest(out / "done.json")
    if small and replay:
        old.record_json(out / "replay.json", {"verified": receipt})
    print(out.name, receipt, "replay", replay, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "trained",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--small", action="store_true")
    run(**vars(p.parse_args()))
