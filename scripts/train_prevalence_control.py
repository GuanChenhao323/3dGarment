"""Give the measured interval predictor the training histogram, never per-address program labels."""

import argparse
import math
from pathlib import Path

import torch
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_interval_program import (
    SEED,
    Program,
    backbone,
    batches,
    directions,
    fit,
    helpers,
    order_hash,
    prepare,
)


def counts(program):
    k = program[:, 0]
    return [int((k == 0).sum()), int(((k == 1) | (k == 2)).sum()), int((k >= 3).sum())]


def assign(measured, histogram):
    n, e, g = histogram
    if (
        min(histogram) < 0
        or n + e + g != len(measured)
        or not torch.isfinite(measured).all()
    ):
        raise ValueError("Invalid histogram")
    source, amount = measured.unbind(1)
    ids = torch.argsort(amount, descending=True, stable=True)
    chosen = ids[: g + e]
    if (source[chosen] == 0).any() or (amount[chosen] <= 0).any():
        raise ValueError("Cannot infer a direction")
    out = torch.zeros_like(measured)
    out[chosen, 0] = 1 + (source[chosen] - 1) % 2
    out[ids[:g], 0] += 2
    out[ids[:g], 1] = amount[ids[:g]].clamp_min(math.log(1.1))
    out[ids[g : g + e], 1] = amount[ids[g : g + e]].clamp_max(math.log(1.1))
    if counts(out) != histogram:
        raise ValueError("Incorrect frequency")
    meta = {
        "totals": histogram,
        "boundaries": [],
        "ease_clipped": int((amount[ids[g : g + e]] > math.log(1.1)).sum()),
        "gather_floor": int((amount[ids[:g]] < math.log(1.1)).sum()),
    }
    for i in (g, g + e):
        if 0 < i < len(ids):
            v = amount[ids[i - 1]]
            meta["boundaries"].append(
                {
                    "cut": float(v),
                    "equal": int((amount == v).sum()),
                    "taken": int((amount[ids[:i]] == v).sum()),
                }
            )
    return out, meta


def sources():
    return {**helpers(), **signature(("train_interval_program",))}


def run(features, data, serial, plain, relations, out, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if not out.resolve().is_relative_to(Path.home().resolve()) or len(x) != 10000:
        raise ValueError("Home only")
    offsets, rows = prepare(net, x, heads(relations, plain, cfg), data, small)
    sizes = [len(row[-1]) for row in rows]
    measured = torch.cat([row[-1][:, 0] for row in rows])
    histogram = counts(torch.cat([row[-1][:, 1] for row in rows]))
    if not small and histogram != [223993, 22573, 55096]:
        raise ValueError("Unexpected histogram")
    labels, meta = assign(measured, histogram)
    # The shared fitter reads its second column in interval mode. Neither contains the original program.
    records = [
        (directions(row[0], row[2]), y[:, None, :].expand(-1, 2, -1))
        for row, y in zip(rows, labels.split(sizes), strict=True)
    ]
    del rows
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
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "orders": orders,
            "small": small,
            "assignment": meta,
        },
    )
    result = fit("interval", records, offsets, orders, out)
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "model": result}
    )
    print("complete", len(records), flush=True)


def load(folder, cfg, plain, relations):
    meta = read(folder / "protocol.json")
    done = read(folder / "done.json")
    f = folder / "interval.pt"
    if (
        meta["small"]
        or meta["code"] != digest(Path(__file__))
        or meta["helpers"] != sources()
        or meta["orders"] != cfg["orders"]
        or meta["paired"] != cfg["paired"]
        or meta["plain"] != digest(plain / "done.json")
        or meta["relations"] != digest(relations / "done.json")
        or meta["seed"] != SEED
        or done["source"] != digest(folder / "protocol.json")
        or done["model"]["weights"] != digest(f)
        or len(done["model"]["history"]) != 18
    ):
        raise ValueError("Stale fit")
    net = Program()
    net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    return net.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
