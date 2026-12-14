"""Compare anonymous ordinal and identity-aligned training of optional panel slots."""

import argparse
import json
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_panel_counts import examples, extract
from train_part_aux import panel_labels
from train_remaining_counts import order_hash

from sewable.gen.train import target_of

MODES = ("ordinal", "aligned")
EMPTY = (0, 0, 0)


def archive(data, paired, cfg, first):
    src = data / "shapes.npz"
    raw = paired / "geometry.train.jsonl"
    if not (
        digest(src) == read(data / "protocol.json")["files"][src.name]
        and cfg["paired"] == digest(paired / "paired.json")
        and read(paired / "paired.json")["train"]["geometry"]["sha256"] == digest(raw)
    ):
        raise ValueError("Unexpected training set")
    with np.load(src, allow_pickle=False) as z:
        offsets = z["offsets"]
        seq = z["steps"][:, 0]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(seq):
        raise ValueError("Incomplete rows")
    if first:
        offsets = offsets[:129]
    rows = []
    for (a, b), item in zip(
        pairwise(offsets), islice(records(raw), len(offsets) - 1), strict=True
    ):
        acts = seq[a:b].tolist()
        plan = extract(acts)
        examples(plan)
        labels = panel_labels(json.loads(target_of(item)), acts)
        if [d for _, _, d in labels] != [u + v for u, v, _ in plan]:
            raise ValueError("Degree discrepancy")
        rows.append([(k, t) for (_, k, _), t in zip(labels, plan, strict=True)])
    return rows, offsets


def encode(rows, mode):
    if mode not in MODES:
        raise ValueError("Unknown alignment")
    items = [
        {name if mode == "aligned" else j: q for j, (name, q) in enumerate(r)}
        for r in rows
    ]
    if any(
        len(d) != len(r) or list(d) != sorted(d)
        for r, d in zip(rows, items, strict=True)
    ):
        raise ValueError("Repeated or unordered slot")
    keys = sorted({k for d in items for k in d})
    vocab = []
    ids = []
    first = 0
    for key in keys:
        options = sorted({d[key] for d in items if key in d})
        if EMPTY in options:
            raise ValueError("Empty panel")
        options = [EMPTY] + options
        lut = {t: first + i for i, t in enumerate(options)}
        ids.append([lut[d.get(key, EMPTY)] for d in items])
        first += len(options)
        vocab.append(options)
    return vocab, torch.tensor(ids).T.contiguous()


class Slots(nn.Module):
    def __init__(self, dim, vocab):
        super().__init__()
        self.group = torch.repeat_interleave(
            torch.arange(len(vocab)), torch.tensor(list(map(len, vocab)))
        )
        self.net = nn.Sequential(
            nn.Linear(dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, len(self.group)),
        )

    def loss(self, x, y):
        z = self.net(x)
        group = self.group.expand(len(x), -1)
        shift = torch.full(y.shape, -torch.inf).scatter_reduce_(
            1, group, z.detach(), "amax"
        )
        logits = z - shift.gather(1, group)
        normal = torch.zeros_like(shift).scatter_add_(1, group, logits.exp())
        return (normal.log() - logits.gather(1, y)).sum(1).mean()


def config(data, plain, cfg):
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "anonymous_pattern",
                "train_part_aux",
                "train_pair_readout",
                "train_anonymous",
                "train_panel_counts",
                "train_remaining_counts",
                "audit_stitch_novelty",
                "edge_program",
            )
        ),
        "seed": SEED,
        "paired": cfg["paired"],
        "training": digest(data / "protocol.json"),
        "plain": digest(plain / "done.json"),
    }


def run(features, data, serial, plain, paired, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and len(x) == 10000
        and len(cfg["orders"]) == 18
    ):
        raise ValueError("Training only")
    rows, offsets = archive(data, paired, cfg, first)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if first else cfg["orders"]
    )
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", config(data, plain, cfg))
    if not first:
        load(out, data, plain, cfg, x, True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=False)
    states = {}
    for mode in MODES:
        vocab, labels = encode(rows, mode)
        torch.manual_seed(SEED)
        model = Slots(x.size(1), vocab)
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        history = []
        for e, h in enumerate(orders):
            chunks = batches(offsets, e)
            if order_hash(chunks) != h:
                raise ValueError("Schedule mismatch")
            total = 0
            for idx in chunks:
                opt.zero_grad(set_to_none=True)
                loss = model.loss(x[idx], labels[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += float(loss.detach()) * len(idx)
            lr.step()
            history.append(total / len(rows))
            print(mode, e + 1, history[-1], flush=True)
        path = folder / (mode + ".pt")
        torch.save(model.state_dict(), path)
        states[mode] = {
            "vocab": vocab,
            "history": history,
            "weights": digest(path),
            "parameters": sum(v.numel() for v in model.parameters()),
        }
    record_json(
        folder / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "orders": orders,
            "n": len(rows),
            "models": states,
        },
    )


def load(out, data, plain, cfg, x, small):
    folder = out / ("first" if small else "all")
    m = read(folder / "done.json")
    if not (
        read(out / "protocol.json") == config(data, plain, cfg)
        and m["source"] == digest(out / "protocol.json")
        and m["n"] == (128 if small else 10000)
        and len(m["orders"]) == (2 if small else 18)
        and (small or m["orders"] == cfg["orders"])
    ):
        raise ValueError("Stale slot weights")
    result = {}
    for mode in MODES:
        entry = m["models"][mode]
        path = folder / (mode + ".pt")
        if entry["weights"] != digest(path) or len(entry["history"]) != len(
            m["orders"]
        ):
            raise ValueError("Model drift")
        net = Slots(x.size(1), entry["vocab"])
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        result[mode] = (net.eval(), entry["vocab"])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
