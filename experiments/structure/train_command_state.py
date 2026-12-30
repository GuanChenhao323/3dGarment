"""Matched training of latent decisions over legal operation vectors."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json

from experiments.structure import command_state as law
from experiments.structure import train_boundary_energy as source
from experiments.structure import train_command_counts as counts
from experiments.structure import train_incident as prior

make = counts.make
encode = counts.encode

height = prior.height
reg = prior.reg
SPEC = Path("docs/shared-command-state.md")
STUDY = "command_state_fit"
ARMS = ("shared", "independent", "layout")


def stamp(root, features, tower, cells, cfg):
    return {
        "baseline": source.stamp(root, features, tower, cells, cfg),
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "depend": [digest(Path(v.__file__)) for v in (counts, law)],
    }


def fit(path, arm, sizes, x, layout, mask, targets, offsets, orders, h):
    if arm == "layout":
        x = torch.zeros_like(x)
    net = make(sizes)
    init = reg.parameters(net)
    count = sum(p.numel() for p in net.parameters())
    file = path / (arm + ".pt")
    log = path / (arm + ".json")
    meta = {"source": h, "initial": init, "parameters": count}
    if log.exists() and path.name != "first":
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
            loss = law.loss(
                net(x[idx], layout[idx]), mask[idx], targets[idx], arm == "independent"
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        hist.append(total / len(x))
        print(arm, epoch + 1, hist[-1], flush=True)
    if log.exists():
        f = read(log)
        if (
            f["trained"] != reg.parameters(net)
            or f["loss"] != hist
            or f["hash"] != digest(file)
            or any(f[k] != v for k, v in meta.items())
        ):
            raise ValueError("Pilot not reproducible")
        print(arm, "pilot replay verified", flush=True)
        return f
    tmp = file.with_suffix(".pending")
    try:
        with tmp.open("xb") as f:
            torch.save(net.state_dict(), f)
        tmp.replace(file)
    finally:
        tmp.unlink(missing_ok=True)
    info = {"trained": reg.parameters(net), **meta, "loss": hist, "hash": digest(file)}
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
    direct = list(map(len, vocab))
    m = read(hist / "done.json")
    if reg.compact([keys, vocab]) != reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Different structural options")
    parent = torch.tensor(m["parent"])
    width = m["width"]
    if sum(direct) != len(m["bank"]) or set(parent.tolist()) != set(range(sum(direct))):
        raise ValueError("Not a refinement")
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
    if not torch.equal(parent[labels["typed"]], y):
        raise ValueError("Wrong structure")
    classes, mask, targets = law.targets(m, y, labels["typed"])
    layout = encode(y, direct)
    sizes = [x.shape[1], layout.shape[1], law.K * (1 + len(classes))]
    summary = {
        "sizes": sizes,
        "ambiguous": int((mask[:, :, 1] >= 0).any(1).sum()),
        "max_support": mask.shape[1],
        "menus": int((mask[:, :, 1] >= 0).sum()),
    }
    print(summary, flush=True)
    fits = {
        k: fit(path, k, sizes, x, layout, mask, targets, offsets, ref["orders"], h)
        for k in ARMS
    }
    if len({f["initial"] for f in fits.values()}) != 1:
        raise ValueError("Initialization mismatch")
    record_json(
        path / "done.json",
        {
            "source": h,
            "n": n,
            "orders": ref["orders"],
            "fits": fits,
            "classes": classes,
            "direct": direct,
            "state": ref["state"],
            **summary,
        },
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
