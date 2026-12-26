"""Isolate the effect of learning operation labels in the spatial layout generator."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from train_typed_links import marginal_loss

from experiments.structure import train_height_routing as height

reg = height.reg
SPEC = Path("docs/height-supervision.md")
STUDY = "supervision_fit"
ARMS = ("direct", "marginal", "shuffled")
PARENT = "5604f9cbde30b0f753a97a2a50ed18768871e71b2d7734ab20cb7b2053849872"
PILOT = "30a56ff7ceefe188a24dc53ce7467534e4206ac3d5d33880913a6cccec880763"


def stamp(root, features, tower, cells, cfg):
    ref = height.stamp(root, features, tower, cells, cfg)
    source = root / height.STUDY
    if (
        read(source / "protocol.json") != ref
        or digest(source / "all/done.json") != PARENT
        or digest(source / "first/done.json") != PILOT
    ):
        raise ValueError("Parent changed")
    return {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "fit": PARENT,
        "pilot": PILOT,
        "parent": digest(source / "protocol.json"),
        "paired": cfg["paired"],
    }


def make(width, bands):
    torch.manual_seed(reg.SEED)
    return height.network(width, bands, "height")


def objective(arm, model, x, y, parent=None, n=None):
    if arm == "marginal":
        return marginal_loss(model, x, y, parent, n)
    if arm not in ("direct", "shuffled"):
        raise ValueError("Invalid supervision")
    return model.loss(x, y)


def fit(path, arm, width, bands, x, y, offsets, orders, h, ref, parent=None, n=None):
    net = make(width, bands)
    init = reg.parameters(net)
    count = sum(p.numel() for p in net.parameters())
    if arm != "direct" and (
        ref["fits"]["height"]["initial"] != init or ref["parameters"] != count
    ):
        raise ValueError("Unmatched initialization")
    if arm != "marginal" and not torch.equal(
        net.group[y], torch.arange(y.shape[1]).expand_as(y)
    ):
        raise ValueError("Wrong label group")
    file = path / (arm + ".pt")
    log = path / (arm + ".json")
    meta = {"source": h, "initial": init, "parameters": count, "classes": sum(width)}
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
            loss = objective(arm, net, x[idx], y[idx], parent, n)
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
    anchors, bands = height.locate(paired, keys, n)
    x, state = reg.visual(features, tower, cells, "train", n)
    hist = root / "regional_fit" / path.name
    if (
        ref["n"] != n
        or ref["bands"] != bands
        or ref["anchors"] != anchors
        or len(ref["orders"]) != (2 if first else 18)
        or any(
            digest(hist / (k + ".npy")) != ref["state"][k]
            or not np.array_equal(v, np.load(hist / (k + ".npy"), allow_pickle=False))
            for k, v in state.items()
        )
    ):
        raise ValueError("Height, order or image drift")
    args = (bands, x, y, offsets, ref["orders"], h, ref)
    direct = list(map(len, vocab))
    fits = {"direct": fit(path, "direct", direct, *args)}
    m = read(hist / "done.json")
    if reg.compact([keys, vocab]) != reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Different structural options")
    parent = torch.tensor(m["parent"])
    width = m["width"]
    if sum(direct) != len(m["bank"]) or set(parent.tolist()) != set(range(sum(direct))):
        raise ValueError("Not a refinement")
    fits["marginal"] = fit(path, "marginal", width, *args, parent=parent, n=sum(direct))
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Declaration drift")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, sz, idx, labels, stats = reg.refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if (
        sz != width
        or not torch.equal(idx, parent)
        or reg.compact(bank) != reg.compact(m["bank"])
        or stats != m["stats"]
        or not torch.equal(parent[labels["shuffled"]], y)
    ):
        raise ValueError("Changed shuffle")
    fits["shuffled"] = fit(
        path,
        "shuffled",
        width,
        bands,
        x,
        labels["shuffled"],
        offsets,
        ref["orders"],
        h,
        ref,
    )
    record_json(
        path / "done.json",
        {
            "source": h,
            "n": n,
            "fits": fits,
            "bands": bands,
            "direct": direct,
            "orders": ref["orders"],
            "stats": stats,
        },
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
