"""Separate sensitivity control for the coefficient on each design's worst seam."""

import argparse
from pathlib import Path

import torch
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_design_pool import MODES, metric_loss, sources
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_remaining_counts import order_hash
from train_stitch_vertex import Vertex

WEIGHT = 0.025


def loss(layer, rows):
    start = 0
    indices = []
    for row in rows:
        if len(row[2]) != 2 * len(row[5]):
            raise ValueError("Broken seam")
        indices.append(row[2] + start)
        start += len(row[0])
    x, y, k, c, t = [torch.cat([r[i] for r in rows]) for i in (0, 1, 3, 4, 5)]
    pred = layer(x)
    coord = F.smooth_l1_loss(pred, y, beta=0.1)
    penalty = metric_loss(
        pred, torch.cat(indices), k, c, t[:, 1], [len(r[5]) for r in rows], "worst"
    )
    return coord, penalty


def scaled(base, out):
    meta = read(out / "protocol.json")
    end = read(out / "done.json")
    file = out / "scaled.pt"
    if (
        meta["base"] != digest(base / "done.json")
        or meta["weight"] != WEIGHT
        or meta["code"] != digest(Path(__file__))
        or meta["helpers"] != signature(meta["helpers"])
        or end["source"] != digest(out / "protocol.json")
        or end["weight"] != digest(file)
        or len(end["history"]) != len(read(base / "protocol.json")["orders"])
    ):
        raise ValueError("Stale scale control")
    layer = Vertex()
    layer.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
    return layer.eval()


def run(features, data, serial, plain, relations, base, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    m = read(base / "protocol.json")
    done = read(base / "done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or done["source"] != digest(base / "protocol.json")
        or set(done["files"]) != set(MODES)
        or m["code"] != digest(Path(__file__).with_name("train_design_pool.py"))
        or m["helpers"] != sources()
        or m["paired"] != cfg["paired"]
        or m["coefficient"] != 10 * WEIGHT
        or m["seed"] != SEED
        or m["plain"] != digest(plain / "done.json")
        or m["relations"] != digest(relations / "done.json")
        or (not m["small"] and m["orders"] != cfg["orders"])
    ):
        raise ValueError("Wrong pooling run")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "base": digest(base / "done.json"),
            "code": digest(Path(__file__)),
            "weight": WEIGHT,
            "helpers": {**sources(), **signature(("train_design_pool",))},
        },
    )
    if (out / "done.json").exists():
        scaled(base, out)
        return
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, m["small"])
    torch.manual_seed(SEED)
    layer = Vertex()
    opt = torch.optim.AdamW(layer.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(m["orders"]), eta_min=0.0003
    )
    history = []
    for epoch, order in enumerate(m["orders"]):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != order:
            raise ValueError("Wrong batch order")
        total = torch.zeros(2, dtype=torch.float64)
        count = 0
        for ids in chunks:
            rows = [cache[i] for i in ids]
            opt.zero_grad(set_to_none=True)
            pos, metric = loss(layer, rows)
            (pos + WEIGHT * metric).backward()
            torch.nn.utils.clip_grad_norm_(
                layer.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += torch.stack((pos.detach(), metric.detach()))
            count += sum(len(r[5]) for r in rows)
        sched.step()
        if count != sum(len(r[5]) for r in cache):
            raise ValueError("Incomplete epoch")
        history.append(
            {
                "steps": len(chunks),
                "seams": count,
                "loss": (total / len(chunks)).tolist(),
            }
        )
        print(epoch + 1, count, history[-1]["loss"], flush=True)
    file = out / "scaled.pt"
    torch.save(layer.state_dict(), file)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "history": history,
            "weight": digest(file),
        },
    )
    scaled(base, out)
    print("complete", len(cache), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "base", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
