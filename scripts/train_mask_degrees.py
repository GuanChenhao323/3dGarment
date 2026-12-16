"""Replay optional-panel training and compare fine and marginal mask supervision."""

import argparse
import json
from pathlib import Path

import torch
from boundary_bundles import config, load, train_rows
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import FIT
from seam_fragments import signature
from train_aligned_quotas import Slots
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_remaining_counts import order_hash

ARMS = ("joint", "weight", "degree")


def log_parts(z, group, count):
    idx = group.expand(len(z), -1)
    shift = z.new_full((len(z), count), -torch.inf).scatter_reduce_(
        1, idx, z.detach(), "amax"
    )
    centered = z - shift.gather(1, idx)
    normal = torch.zeros_like(shift).scatter_add_(1, idx, centered.exp())
    return shift, centered, normal.log()


class Objective:
    def __init__(self, keys, vocab):
        n = sum(len(k) == 1 for k in keys)
        if not n or any(len(k) != 1 for k in keys[:n]) or len(keys) != len(vocab):
            raise ValueError("Expected leading panel groups")
        classes = {}
        ids = []
        for i, masks in enumerate(vocab[:n]):
            if masks[0] or any(not m or not set(m) <= {0, 1} for m in masks[1:]):
                raise ValueError("Invalid mask")
            for m in masks:
                key = (i, sum(m) if m else -1)
                ids.append(classes.setdefault(key, len(classes)))
        self.ids = torch.tensor(ids)
        self.n = n
        self.count = len(classes)

    def __call__(self, z, group, y, arm):
        shift, centered, normal = log_parts(z, group, y.size(1))
        fine = normal - centered.gather(1, y)
        loss = fine.sum(1)
        if arm == "joint":
            return loss.mean()
        if arm == "weight":
            extra = fine[:, : self.n]
        elif arm == "degree":
            u, _, v = log_parts(z[:, : len(self.ids)], self.ids, self.count)
            target = self.ids[y[:, : self.n]]
            extra = (shift[:, : self.n] - u.gather(1, target)) + (
                normal[:, : self.n] - v.gather(1, target)
            )
        else:
            raise ValueError("Unknown objective")
        return (loss + extra.sum(1)).mean()


def protocol(data, plain, cfg):
    base = config(data, plain, cfg)
    return {
        "code": digest(Path(__file__)),
        "helpers": {
            **base["helpers"],
            **signature(
                ("boundary_bundles", "plan_conditional_links", "propose_bundle_graphs")
            ),
        },
        "plan": digest(Path("docs/mask-degrees.md")),
        "fit": FIT,
        "base": base,
        "arms": list(ARMS),
    }


def restore(root, data, plain, cfg, x, first):
    out = root / "degrees"
    folder = out / ("first" if first else "all")
    m = read(folder / "done.json")
    if not (
        read(out / "protocol.json") == protocol(data, plain, cfg)
        and m["source"] == digest(out / "protocol.json")
        and m["n"] == (128 if first else 10000)
        and (len(m["orders"]) == 2 if first else m["orders"] == cfg["orders"])
    ):
        raise ValueError("Unexpected comparison")
    nets = {}
    for arm in ARMS:
        p = folder / (arm + ".pt")
        if digest(p) != m["fits"][arm]["weights"] or len(
            m["fits"][arm]["history"]
        ) != len(m["orders"]):
            raise ValueError("Unverified weights")
        net = Slots(x.size(1), m["vocab"])
        net.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
        nets[arm] = net.eval()
    return nets, list(map(tuple, m["keys"])), m["vocab"]


def train(features, data, serial, plain, paired, archive, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    base = archive / "fit"
    if (
        digest(base / "all/done.json") != FIT
        or len(x) != 10000
        or len(cfg["orders"]) != 18
    ):
        raise ValueError("Changed inputs")
    frozen, old_keys, old_vocab = load(base, data, plain, cfg, x, first)
    n = 128 if first else 10000
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    if keys != old_keys or json.loads(json.dumps(vocab)) != old_vocab:
        raise ValueError("Vocabulary mismatch")
    objective = Objective(keys, vocab)
    out = root / "degrees"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", protocol(data, plain, cfg))
    if not first:
        restore(root, data, plain, cfg, x, True)
    label = "first" if first else "all"
    folder = out / label
    folder.mkdir()
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if first else cfg["orders"]
    )
    fits = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        net = Slots(x.size(1), vocab)
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        hist = []
        for e, h in enumerate(orders):
            chunks = batches(offsets, e)
            if order_hash(chunks) != h:
                raise ValueError("Changed order")
            total = 0.0
            for idx in chunks:
                opt.zero_grad(set_to_none=True)
                loss = objective(net.net(x[idx]), net.group, y[idx], arm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += float(loss.detach()) * len(idx)
            lr.step()
            hist.append(total / n)
            print(arm, e + 1, hist[-1], flush=True)
        if arm == "joint" and (
            read(base / label / "done.json")["history"] != hist
            or any(
                not torch.equal(a, b)
                for a, b in zip(net.parameters(), frozen.parameters(), strict=True)
            )
        ):
            raise ValueError("Failed Joint replay")
        p = folder / (arm + ".pt")
        torch.save(net.state_dict(), p)
        fits[arm] = {"history": hist, "weights": digest(p)}
    record_json(
        folder / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "n": n,
            "keys": keys,
            "vocab": vocab,
            "orders": orders,
            "fits": fits,
        },
    )
    restore(root, data, plain, cfg, x, first)
    print("sealed fits", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "archive", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
