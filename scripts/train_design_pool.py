"""Train coordinate decoders with seam, design and worst-seam pooling."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_reachable_vertex import lengths, penalty, prepare, remaining
from train_remaining_counts import order_hash
from train_stitch_vertex import Vertex
from transfer_vertex import helpers

MODES = ("seam", "design", "worst")


def sources():
    return {
        **helpers(),
        **signature(
            (
                "transfer_vertex",
                "train_reachable_vertex",
                "train_stitch_vertex",
                "train_remaining_counts",
            )
        ),
    }


def pool(errors, counts, mode):
    if (
        mode not in MODES
        or errors.ndim != 1
        or not counts
        or min(counts) <= 0
        or sum(counts) != len(errors)
    ):
        raise ValueError("Invalid design boundaries")
    losses = F.smooth_l1_loss(
        errors, torch.zeros_like(errors), beta=0.1, reduction="none"
    )
    if mode == "seam":
        return losses.mean()
    return torch.stack(
        [v.mean() if mode == "design" else v.amax() for v in losses.split(counts)]
    ).mean()


def metric_loss(pred, idx, k, c, labels, counts, mode):
    xy = 120 * pred.sinh()
    delta = xy[idx[:, 1]] - xy[idx[:, 0]]
    size = lengths(delta, k, c).reshape(-1, 2)
    span = delta.abs().sum(1).reshape(-1, 2)
    return pool(remaining(size, span, labels, 10.0) / 120.0, counts, mode)


def fit(cache, offsets, orders, out, mode):
    file = out / (mode + ".pt")
    marker = out / (mode + ".json")
    source = digest(out / "protocol.json")
    if marker.exists():
        existing = read(marker)
        if (
            existing["weights"] != digest(file)
            or existing["source"] != source
            or len(existing["history"]) != len(orders)
        ):
            raise ValueError("Stale fit")
        return
    torch.manual_seed(SEED)
    net = Vertex()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, order in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != order:
            raise ValueError("Changed order")
        total = np.zeros(2)
        count = 0
        for ids in chunks:
            group = [cache[i] for i in ids]
            idx = torch.cat(
                [
                    r[2] + int(offset)
                    for r, offset in zip(
                        group,
                        np.cumsum([0] + [len(r[0]) for r in group[:-1]]),
                        strict=True,
                    )
                ]
            )
            x, target, k, c, y = [
                torch.cat([r[j] for r in group]) for j in (0, 1, 3, 4, 5)
            ]
            opt.zero_grad(set_to_none=True)
            pred = net(x)
            position = F.smooth_l1_loss(pred, target, beta=0.1)
            metric = metric_loss(
                pred, idx, k, c, y[:, 1], [len(r[5]) for r in group], mode
            )
            if (
                epoch == 0
                and not count
                and mode == "seam"
                and not torch.equal(
                    metric.detach(), penalty(pred.detach(), idx, k, c, y[:, 1], 10.0)
                )
            ):
                raise ValueError("Old and pooled seam objectives disagree")
            loss = position + 0.25 * metric
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += np.array([float(position.detach()), float(metric.detach())])
            count += len(y)
        sched.step()
        if count != sum(len(r[5]) for r in cache):
            raise ValueError("Lost seams")
        history.append(
            {
                "seams": count,
                "steps": len(chunks),
                "loss": (total / len(chunks)).tolist(),
            }
        )
        print(
            mode,
            epoch + 1,
            count,
            np.round(total / len(chunks), 6).tolist(),
            flush=True,
        )
    torch.save(net.state_dict(), file)
    record_json(
        marker,
        {"mode": mode, "history": history, "weights": digest(file), "source": source},
    )


def run(features, data, serial, plain, relations, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18:
        raise ValueError("Wrong cohort")
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if small else cfg["orders"]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": sources(),
            "seed": SEED,
            "paired": cfg["paired"],
            "budget": 10,
            "coefficient": 0.25,
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "orders": orders,
            "n": len(cache),
            "small": small,
        },
    )
    files = {}
    for m in MODES:
        fit(cache, offsets, orders, out, m)
        files[m] = digest(out / (m + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(cache), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
