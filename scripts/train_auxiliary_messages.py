"""A matched procedural supervision control with no predicted messages in the drawing."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_anonymous import SEED, batches
from train_edge_messages import Drawing, config, load, losses, pack, prepare, slots
from train_pair_readout import backbone
from train_remaining_counts import order_hash

HELPERS = (
    "train_edge_messages",
    "train_anonymous",
    "train_remaining_counts",
    "train_pair_readout",
)


class Auxiliary(Drawing):
    def forward(self, x, packed, plain=False):
        # Keep the rule logits and their loss. Both ports see the constant equality marker.
        return super().forward(x, packed, True)


def fit(cls, x, rows, labels, orders, nslots, weights):
    offsets, items, kinds, values = rows
    torch.manual_seed(SEED)
    net = cls(x.shape[1], nslots)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(orders), eta_min=0.0003
    )
    history = []
    for epoch, stamp in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != stamp:
            raise ValueError("Changed minibatches")
        total = torch.zeros(6)
        for ids in chunks:
            packed = pack([items[i] for i in ids])
            opt.zero_grad(set_to_none=True)
            v = losses(net, x[ids], packed, kinds, values, labels)
            (v @ torch.tensor(weights)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += len(ids) * v.detach()
        scheduler.step()
        history.append((total / len(items)).tolist())
        print(cls.__name__, epoch + 1, [round(v, 6) for v in history[-1]], flush=True)
    return net, history


def spec(root, cfg, data, plain):
    path = data / "program.npy"
    if digest(path) != read(data / "protocol.json")["files"][path.name]:
        raise ValueError("Labels changed")
    base = config(cfg, data, plain, root / "fit")
    if base != read(root / "messages/protocol.json"):
        raise ValueError("Training conditions changed")
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(HELPERS),
        "paired": cfg["paired"],
        "program": digest(path),
        "source": digest(root / "messages/protocol.json"),
        "pilot": digest(root / "messages/first/done.json"),
        "full": digest(root / "messages/all/done.json"),
    }


def model(root, cfg, data, plain, x, out, first):
    part = "first" if first else "all"
    file = out / part / "auxiliary.pt"
    data_json = read(out / part / "done.json")
    if not (
        spec(root, cfg, data, plain) == read(out / "protocol.json")
        and data_json["source"] == digest(out / "protocol.json")
        and data_json["weights"] == digest(file)
        and data_json["matched"] == digest(root / "messages" / part / "done.json")
        and data_json["orders"]
        == read(root / "messages" / part / "done.json")["orders"]
        and len(data_json["history"]) == (2 if first else 18)
        and data_json["n"] == (128 if first else 10000)
    ):
        raise ValueError("Unmatched control")
    net = Auxiliary(x.shape[1], len(slots(root / "fit")))
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return net.eval()


def train(features, data, serial, plain, paired, root, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and len(x) == 10000
        and cfg["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Invalid split")
    part = "first" if first else "all"
    trained = root / "messages"
    fit_dir = root / "fit"
    nslots = len(slots(fit_dir))
    base = load(trained, fit_dir, cfg, data, plain, x, first)["program"]
    prior = read(trained / part / "done.json")
    orders = prior["orders"]
    weights = read(trained / "protocol.json")["weights"]
    meta = spec(root, cfg, data, plain)
    if not first:
        model(root, cfg, data, plain, x, out, True)
    folder = out / part
    folder.mkdir(parents=True, exist_ok=False)
    record_json(out / "protocol.json", meta)
    rows = prepare(data, paired, slots(fit_dir), first)
    labels = torch.from_numpy(np.load(data / "program.npy", allow_pickle=False))
    if first:
        replica, history = fit(Drawing, x, rows, labels, orders, nslots, weights)
        if history != prior["models"]["program"]["history"] or any(
            not torch.equal(v, replica.state_dict()[k])
            for k, v in base.state_dict().items()
        ):
            raise ValueError("Failed to reproduce procedural pilot")
        print("identical program replay", flush=True)
    net, history = fit(Auxiliary, x, rows, labels, orders, nslots, weights)
    params = sum(v.numel() for v in net.parameters())
    if params != prior["models"]["program"]["parameters"]:
        raise ValueError("Capacity changed")
    file = folder / "auxiliary.pt"
    torch.save(net.state_dict(), file)
    record_json(
        folder / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "weights": digest(file),
            "matched": digest(trained / part / "done.json"),
            "orders": orders,
            "history": history,
            "n": len(rows[1]),
            "parameters": params,
        },
    )
    model(root, cfg, data, plain, x, out, first)
    print("complete", part, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    train(**vars(ap.parse_args()))
