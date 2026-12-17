"""Train the original bundle network with degree-balanced normalization."""

import argparse
import json
from pathlib import Path

import torch
from boundary_bundles import (
    SEED,
    Slots,
    backbone,
    batches,
    config,
    order_hash,
    train_rows,
)
from plan_conditional_links import private
from port_balance import PortBalance
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import FIT
from seam_fragments import signature

PLAN = Path("docs/port-balance.md")


def stamp(data, plain, cfg, root):
    if digest(root.parent / "fit/all/done.json") != FIT:
        raise ValueError("Original model changed")
    base = config(data, plain, cfg)
    if read(root.parent / "fit/protocol.json") != base:
        raise ValueError("Mismatched features")
    return {
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "fit": FIT,
        "paired": cfg["paired"],
        "helpers": {
            **base["helpers"],
            **signature(("boundary_bundles", "port_balance", "plan_conditional_links")),
        },
    }


def verify(root, meta, cfg, small):
    out = root / "port_balance_fit"
    folder = out / ("first" if small else "all")
    info = read(folder / "done.json")
    if not (
        read(out / "protocol.json") == meta
        and info["source"] == digest(out / "protocol.json")
        and info["n"] == (128 if small else 10000)
        and info["weights"] == digest(folder / "weights.pt")
        and len(info["history"]) == len(info["orders"]) == (2 if small else 18)
        and (small or info["orders"] == cfg["orders"])
    ):
        raise ValueError("Stale training")
    return info


def run(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18:
        raise ValueError("Cohort")
    meta = stamp(data, plain, cfg, root)
    out = root / "port_balance_fit"
    if not first:
        verify(root, meta, cfg, True)
    n = 128 if first else 10000
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if first else cfg["orders"]
    )
    if not first:
        old = read(root.parent / "fit/all/done.json")
        if old["orders"] != orders or json.loads(json.dumps([keys, vocab])) != [
            old["keys"],
            old["vocab"],
        ]:
            raise ValueError("Changed menu")
    bound = PortBalance(keys, vocab)
    bound.validate(y)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    folder = out / ("first" if first else "all")
    folder.mkdir()
    torch.manual_seed(SEED)
    model = Slots(x.size(1), vocab)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    print(
        "groups, logits, arcs",
        len(keys),
        len(model.group),
        sum(len(x[0]) for x in bound.layers),
    )
    for epoch, h in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != h:
            raise ValueError("Batch drift")
        total = baseline = 0.0
        for ids in chunks:
            opt.zero_grad(set_to_none=True)
            raw, values = bound.objective(model.net(x[ids]), y[ids])
            if (values < -0.001).any() or (values > raw + 0.001).any():
                raise ValueError("Bound violated")
            loss = values.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(ids)
            baseline += float(raw.detach().sum())
        lr.step()
        hist.append({"bound": total / n, "independent_on_same_logits": baseline / n})
        print(epoch + 1, hist[-1], flush=True)
    path = folder / "weights.pt"
    torch.save(model.state_dict(), path)
    record_json(
        folder / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "n": n,
            "orders": orders,
            "history": hist,
            "weights": digest(path),
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )
    verify(root, meta, cfg, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
