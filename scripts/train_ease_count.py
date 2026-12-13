"""Match the number of ease labels while retaining all original measured gathers."""

import argparse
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
from train_prevalence_control import counts


def assign(measured, n):
    # Use the original classes even if a stored float32 log ratio is on a boundary.
    a = measured[:, 0]
    idx = torch.where((a == 1) | (a == 2))[0]
    if not 0 < n <= len(idx):
        raise ValueError("Cannot reach desired allowance count")
    order = idx[torch.argsort(measured[idx, 1], descending=True, stable=True)]
    y = measured.clone()
    y[order[n:]] = 0
    if counts(y)[1] != n or not torch.equal(y[a >= 3], measured[a >= 3]):
        raise ValueError("Changed gathers")
    v = measured[order[n - 1], 1]
    return y, {
        "totals": counts(y),
        "cut": float(v),
        "equal": int((measured[idx, 1] == v).sum()),
        "taken": int((measured[order[:n], 1] == v).sum()),
    }


def sources():
    return {
        **helpers(),
        **signature(("train_interval_program", "train_prevalence_control")),
    }


def run(features, data, serial, plain, relations, out, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if not out.resolve().is_relative_to(Path.home().resolve()) or len(x) != 10000:
        raise ValueError("Home only")
    offsets, rows = prepare(net, x, heads(relations, plain, cfg), data, small)
    sizes = [len(row[-1]) for row in rows]
    measured = torch.cat([row[-1][:, 0] for row in rows])
    n = sum(counts(row[-1][:, 1])[1] for row in rows)
    if not small and n != 22573:
        raise ValueError("Unexpected training count")
    labels, meta = assign(measured, n)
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
    result = fit("measured", records, offsets, orders, out)
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "model": result}
    )
    print("complete", len(records), flush=True)


def load(folder, cfg, plain, relations):
    meta = read(folder / "protocol.json")
    done = read(folder / "done.json")
    f = folder / "measured.pt"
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
