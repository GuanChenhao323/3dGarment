"""Read continuous gather commands on predicted ordered panel pairs."""

import argparse
from pathlib import Path

import numpy as np
import torch
import train_signed_feed as feed
from anonymous_pattern import plan
from torch import nn
from torch.nn import functional as F

from experiments.structure import predict_neural_gather_count as src

old = src.old
model = src.model
STUDY = "fit_panel_amounts"
SPEC = Path("docs/panel-amount-training.md")
ARMS = ("edge", "panel")


def groups(seams, roles):
    keys = {}
    index = []
    for (a, b, _), r in zip(seams, roles, strict=True):
        if r == 0:
            continue
        if r not in (1, 2):
            raise ValueError("Unexpected donor")
        key = (a[0], b[0]) if r == 1 else (b[0], a[0])
        index.append(keys.setdefault(key, len(keys)))
    return torch.tensor(index, dtype=torch.long)


def pool(x, idx):
    sums = torch.zeros_like(x).index_add_(0, idx, x)
    count = torch.bincount(idx, minlength=len(x)).to(x)
    return sums[idx] / count[idx, None]


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(nn.Linear(1440, 16), nn.SiLU())
        self.change = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, feed.K))
        nn.init.zeros_(self.change[-1].weight)
        nn.init.zeros_(self.change[-1].bias)

    def forward(self, h, base, images, owner, idx=None):
        if idx is not None:
            h = pool(h, idx)
            base = pool(base, idx)
        v = self.image(images)[owner]
        return base + self.change(torch.cat((h, v), dim=-1))


def average(logits, law, owner, count):
    ce = F.cross_entropy(logits, law, reduction="none")
    totals = ce.new_zeros(count).index_add_(0, owner, ce)
    return (totals / torch.bincount(owner, minlength=count)).mean()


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
    columns = []
    ids = [0]
    chosen = []
    for i, (a, _, idx, _, _, y) in enumerate(rows):
        roles, law = feed.encode_label(y[:, 1])
        j = torch.where(roles > 0)[0]
        if not len(j):
            continue
        side = roles[j] - 1
        t = actions[offsets[i] : offsets[i + 1]].tolist()
        index = groups(plan(t)[1], roles.tolist())
        state = feed.directions(a, idx)
        h = reader.layer[:-1](state)[j, side]
        z = reader(state)[1][j, side]
        if h.shape != (len(index), 64) or z.shape != (len(index), feed.K):
            raise ValueError("Bad features")
        columns.append((h, z, law[j], index))
        ids.append(ids[-1] + len(j))
        chosen.append(i)
    if ids[-1] != (788 if small else 55096):
        raise ValueError("Training population changed")
    print(
        "support",
        len(chosen),
        ids[-1],
        sum(int(c[-1].max()) + 1 for c in columns),
        flush=True,
    )
    return (
        *(torch.cat(col) for col in zip(*columns, strict=True)),
        torch.tensor(ids),
        torch.tensor(chosen),
    )


def batch(ids, offsets, groups):
    sizes = offsets[ids + 1] - offsets[ids]
    owner = torch.arange(len(ids)).repeat_interleave(sizes)
    start = sizes.cumsum(0) - sizes
    index = offsets[ids][owner] + torch.arange(len(owner)) - start[owner]
    return index, owner, groups[index] + start[owner]


def fit(arm, cache, x, epochs):
    features, base, labels, groups, offsets, chosen = cache
    torch.manual_seed(1212)
    gen = torch.Generator().manual_seed(1212)
    head = Correction()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        tally = 0.0
        for ids in torch.randperm(len(chosen), generator=gen).split(64):
            index, owner, panel = batch(ids, offsets, groups)
            z = head(
                features[index],
                base[index],
                x[chosen[ids]],
                owner,
                panel if arm == "panel" else None,
            )
            loss = average(z, labels[index], owner, len(ids))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tally += len(ids) * loss.item()
        sched.step()
        history.append(
            {"epoch": epoch + 1, "mean": tally / len(chosen), "support": len(chosen)}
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
        "plan": model.signature(("anonymous_pattern", "train_pair_readout")),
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
