"""Matched image-to-incidence training with a seam-local intent head and conditional masks."""

import argparse
import hashlib
import json
import math
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from decode_image_incidence import Decoder
from fit_image_incidence import SEED, source
from fit_visual_mates import geometry_targets
from mate_image_features import load
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from torch import nn
from torch.nn import functional as F

from sewable.gen.stitch_program import ARMS, expand
from sewable.gen.train import target_of


def labels(obj, arm, lookup, stats):
    g = {k: v for k, v in obj.items() if k != "relations"}
    if (arm == "program") != ("relations" in obj) or arm not in ARMS:
        raise ValueError("Wrong supervision")
    ops = expand(g, obj["relations"]) if arm == "program" else None
    panels = {p["name"]: p for p in g["panels"]}
    for i, (x, y, flip) in enumerate(g["stitches"]):
        a, b = sorted((x, y))
        j = lookup[("seam", *a, *b, flip)]
        if ops is None:
            lengths = [float(curve(panels[k], idx).length()) for k, idx in (a, b)]
            if min(lengths) < 0 or not all(map(math.isfinite, lengths)):
                raise ValueError("Invalid arc length")
            stats["zero_arc_pairs"] += int(min(lengths) == 0)
            stats["floored_pairs"] += int(min(lengths) < 0.1)
            cls, _, amount = geometry_targets(*lengths)
        else:
            op = ops[i]
            cls = (
                0
                if op[0] == "seam_equal"
                else (1 if op[1] == a else 2) + (2 if op[0] == "gather" else 0)
            )
            amount = (
                0.0 if cls == 0 else (math.log1p(op[3]) if cls < 3 else math.log(op[3]))
            )
        yield j, cls, amount if cls else 0.0


def supervision(paired, arm, dec, y, stats):
    path = paired / f"{arm}.train.jsonl"
    if digest(path) != read(paired / "paired.json")["train"][arm]["sha256"]:
        raise ValueError("Changed supervision")
    lut = {k: j for j, k in enumerate(dec.v)}
    result = []
    ids = set()
    with path.open() as f:
        for i, rec in enumerate(islice(map(json.loads, f), len(y))):
            if rec["split"] != "train" or rec["design_id"] in ids:
                raise ValueError("Training split changed")
            ids.add(rec["design_id"])
            group = sorted(labels(json.loads(target_of(rec)), arm, lut, stats))
            if [x[0] for x in group] != [
                j for j in np.flatnonzero(y[i]) if dec.v[j][0] == "seam"
            ]:
                raise ValueError("Supervision does not cover identical links")
            result.append(group)
    if len(ids) != len(y):
        raise ValueError("Short training input")
    return torch.tensor(
        [item for group in result for item in group], dtype=torch.float32
    ), np.cumsum([0] + list(map(len, result)))


class Joint(nn.Module):
    def __init__(self, width, dec):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(width, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.incidence = nn.Linear(192, len(dec.v))
        self.embed = nn.Embedding(len(dec.v), 32)
        self.intent = nn.Sequential(nn.Linear(192, 48), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(80, 64), nn.SiLU(), nn.Linear(64, 10))
        self.names = torch.tensor(list(dec.names.values()))
        self.masks = torch.tensor([j for x in dec.names for j in dec.masks[x]])
        self.owner = torch.tensor(
            [i for i, x in enumerate(dec.names) for _ in dec.masks[x]]
        )
        self.binary = torch.tensor([*dec.names.values(), *dec.links])

    def log_masks(self, s):
        # One variable-length softmax per name, calculated in parallel.
        logits = s[:, self.masks]
        groups = self.owner.expand(len(s), -1)
        zero = logits.new_zeros((len(s), len(self.names)))
        peak = zero.scatter_reduce(
            1, groups, logits.detach(), "amax", include_self=False
        )
        z = logits - peak[:, self.owner]
        total = zero.scatter_add(1, groups, z.exp())
        return z - total.log()[:, self.owner]

    def probability(self, h):
        s = self.incidence(h)
        p = s.sigmoid()
        p[:, self.masks] = self.log_masks(s).exp() * p[:, self.names][:, self.owner]
        if not torch.allclose(
            torch.zeros_like(p[:, self.names]).scatter_add(
                1, self.owner.expand(len(s), -1), p[:, self.masks]
            ),
            p[:, self.names],
            atol=1e-5,
        ):
            raise ValueError("Boundary probability was lost")
        return p

    def rules(self, h, local, j):
        return self.head(torch.cat((self.intent(h)[local], self.embed(j)), dim=1))

    def loss(self, x, y, local, targets):
        h = self.trunk(x)
        s = self.incidence(h)
        b = F.binary_cross_entropy_with_logits(
            s[:, self.binary], y[:, self.binary], reduction="sum"
        )
        m = -(self.log_masks(s) * y[:, self.masks]).sum()
        pred = self.rules(h, local, targets[:, 0].long())
        cls = targets[:, 1].long()
        ce = F.cross_entropy(pred[:, :5], cls, reduction="sum")
        value = pred[torch.arange(len(cls)), 5 + cls]
        mag = F.smooth_l1_loss(value, targets[:, 2], beta=0.1, reduction="none")
        return (b + m + ce + ((cls != 0) * mag).sum()) / len(x)


def run(paired, features, out, pilot):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home outputs only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    vocab, y, manifest = source(paired, features, pilot)
    d = Decoder(vocab)
    x, val = [torch.from_numpy(load(features, k, pilot)) for k in ("train", "val")]
    mean, std = x.mean(0), x.std(0).clamp_min(0.01)
    x, val = [((v - mean) / std).clamp(-5, 5) for v in (x, val)]
    data = torch.from_numpy(y)
    epochs = 3 if pilot else 32
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": manifest["paired"],
            "blocks": manifest["blocks"],
            "pilot": pilot,
            "epochs": epochs,
            "seed": SEED,
            "batch": 128,
            "sources": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "fit_image_incidence",
                    "fit_visual_mates",
                    "probe_mate_length",
                    "mate_image_features",
                    "decode_image_incidence",
                )
            },
        },
    )
    np.save(out / "inventory.npy", y.astype(np.uint8), allow_pickle=False)
    for arm in ARMS:
        folder = out / arm
        folder.mkdir()
        (folder / "inventory.npy").hardlink_to(out / "inventory.npy")
        stats = {"zero_arc_pairs": 0, "floored_pairs": 0} if arm == "geometry" else {}
        labels_, offsets = supervision(paired, arm, d, y, stats)
        print(arm, len(labels_), stats, flush=True)
        torch.manual_seed(SEED)
        net = Joint(x.shape[1], d)
        with torch.no_grad():
            freq = (data.sum(0) + 0.5) / (len(data) + 1)
            net.incidence.bias.copy_(torch.logit(freq))
            net.incidence.bias[net.masks] = freq[net.masks].log()
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
        history = []
        batches = []
        for epoch in range(epochs):
            order = torch.randperm(len(x))
            batches.append(hashlib.sha256(order.numpy().tobytes()).hexdigest())
            total = 0.0
            for idx in order.split(128):
                starts, ends = offsets[idx.numpy()], offsets[idx.numpy() + 1]
                indices = torch.from_numpy(
                    np.concatenate(
                        [np.arange(a, b) for a, b in zip(starts, ends, strict=True)]
                    )
                )
                local = torch.from_numpy(np.repeat(np.arange(len(idx)), ends - starts))
                opt.zero_grad(set_to_none=True)
                loss = net.loss(x[idx], data[idx], local, labels_[indices])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite objective")
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            sched.step()
            history.append(total / len(x))
            print(arm, epoch + 1, history[-1], flush=True)
        if (
            arm == "program"
            and batches != read(out / "geometry/protocol.json")["batches"]
        ):
            raise ValueError("Changed training order")
        net.eval()
        with torch.no_grad():
            p = net.probability(net.trunk(val)).numpy()
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite probabilities")
        torch.save(
            {"model": net.state_dict(), "mean": mean, "std": std}, folder / "net.pt"
        )
        np.save(folder / "prob.npy", p, allow_pickle=False)
        record_json(
            folder / "protocol.json",
            {
                **manifest,
                "joint": digest(out / "protocol.json"),
                "arm": arm,
                "history": history,
                "batches": batches,
                "stats": stats,
                "targets": len(labels_),
                "files": {
                    name: digest(folder / name)
                    for name in ("net.pt", "prob.npy", "inventory.npy")
                },
            },
        )
    print("complete", len(x), len(val))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "features", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
