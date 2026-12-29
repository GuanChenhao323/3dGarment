"""Match every training choice except the scope of marginalization."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json

from experiments.structure import program_mixture as model

height = model.height
reg = height.reg
SPEC = Path("docs/shared-program-mixture.md")
STUDY = "shared_program_fit"
ARMS = ("independent", "shared")


def stamp(root, features, tower, cells, cfg):
    return {
        "height": height.stamp(root, features, tower, cells, cfg),
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "model": digest(Path(model.__file__)),
        "helpers": reg.signature(
            (
                "anonymous_pattern",
                "boundary_bundles",
                "train_typed_links",
                "edge_program",
            )
        ),
    }


def make(sizes):
    torch.manual_seed(reg.SEED)
    return model.Reader(sizes)


def fit(path, arm, sizes, x, rows, offsets, orders, h):
    net = make(sizes)
    init = reg.parameters(net)
    count = sum(p.numel() for p in net.parameters())
    file = path / (arm + ".pt")
    log = path / (arm + ".json")
    meta = {"source": h, "initial": init, "parameters": count}
    if log.exists():
        f = read(log)
        if (
            any(f[k] != v for k, v in meta.items())
            or digest(file) != f["hash"]
            or len(f["loss"]) != len(orders)
        ):
            raise ValueError("Bad restart")
        return f
    torch.manual_seed(reg.SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    for epoch, check in enumerate(orders):
        batches = reg.batches(offsets, epoch)
        if reg.order_hash(batches) != check:
            raise ValueError("Different training order")
        total = 0.0
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            ids, r = model.pack([rows[int(j)] for j in idx])
            gate, parts = net(x[idx], ids, r[:, :5])
            loss = model.loss(gate, model.observed(parts, r[:, 5:]), ids, arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        hist.append(total / len(x))
        print(arm, epoch + 1, hist[-1], flush=True)
    tmp = file.with_suffix(".pending")
    try:
        with tmp.open("xb") as f:
            torch.save(net.state_dict(), f)
        tmp.replace(file)
    finally:
        tmp.unlink(missing_ok=True)
    info = {**meta, "loss": hist, "hash": digest(file)}
    record_json(log, info)
    return info


def run(features, data, serial, plain, paired, root, tower, cells, first):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp(root, features, tower, cells, cfg))
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != h or pilot["n"] != 128 or set(pilot["fits"]) != set(ARMS):
            raise ValueError("Missing pilot")
    path = out / ("first" if first else "all")
    path.mkdir(exist_ok=True)
    ref = read(root / height.STUDY / path.name / "done.json")
    n = 128 if first else 10000
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, n)
    hist = root / "regional_fit" / path.name
    m = read(hist / "done.json")
    if (
        reg.compact([keys, vocab]) != reg.compact([m["keys"], m["vocab"]])
        or len(ref["orders"]) != (2 if first else 18)
        or ref["n"] != n
    ):
        raise ValueError("Control drift")
    x, state = reg.visual(features, tower, cells, "train", n)
    if any(
        digest(hist / (k + ".npy")) != ref["state"][k]
        or not np.array_equal(v, np.load(hist / (k + ".npy"), allow_pickle=False))
        for k, v in state.items()
    ):
        raise ValueError("Visual drift")
    slots = model.Slots(keys, vocab, ref["bands"])
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Unverified labels")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        rows, centers = slots.training(
            y,
            offsets,
            z["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    seams = sum(map(len, rows))
    print("rows", n, "seams", seams, "sizes", slots.sizes, flush=True)
    if seams != m["stats"]["stitches"]:
        raise ValueError("Missing labels")
    fits = {
        k: fit(path, k, slots.sizes, x, rows, offsets, ref["orders"], h) for k in ARMS
    }
    if len({v["initial"] for v in fits.values()}) != 1:
        raise ValueError("Different initialization")
    record_json(
        path / "done.json",
        {
            "source": h,
            "n": n,
            "seams": seams,
            "fits": fits,
            "orders": ref["orders"],
            "sizes": slots.sizes,
            "centers": centers,
            "bands": ref["bands"],
            "state": ref["state"],
        },
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
