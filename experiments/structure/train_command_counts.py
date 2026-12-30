"""Learn a distribution over jointly feasible command totals from images and layouts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json

from experiments.structure import train_boundary_energy as source
from experiments.structure import train_incident as prior

height = prior.height
reg = prior.reg
SPEC = Path("docs/learn-command-totals.md")
STUDY = "command_count_fit"
ARMS = ("aligned", "layout")


def stamp(root, features, tower, cells, cfg):
    return {
        "baseline": source.stamp(root, features, tower, cells, cfg),
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
    }


def option_counts(bank):
    return [
        [(sum(c >= 3 for c in t), sum(c in (1, 2) for c in t)) for t, _, _ in choices]
        or [(0, 0)]
        for choices in bank
    ]


def feasible(options, picks):
    states = {(0, 0)}
    for i in picks:
        if options[i] != [(0, 0)]:
            states = {(g + a, e + b) for g, e in states for a, b in set(options[i])}
    return states


def relative(states):
    g, e = map(min, zip(*states, strict=True))
    return {(a - g, b - e): (int(a), int(b)) for a, b in sorted(states)}


def encode(picks, sizes):
    off = torch.tensor(np.cumsum([0, *sizes]))
    if picks.shape[1] != len(sizes) or ((picks < off[:-1]) | (picks >= off[1:])).any():
        raise ValueError("Unrecognized layout")
    x = torch.zeros(len(picks), sum(sizes))
    x.scatter_(1, picks.long(), 1.0)
    x[:, off[:-1]] = 0
    return x


def supervision(bank, y, typed):
    options = option_counts(bank)
    values = torch.tensor([v for group in options for v in group])
    targets = values[typed.long()].sum(1).tolist()
    rows = [relative(feasible(options, picks)) for picks in y.tolist()]
    keys = sorted(set().union(*rows))
    index = {k: i for i, k in enumerate(keys)}
    mask = torch.zeros(len(y), len(keys), dtype=torch.bool)
    ids = []
    for i, (r, t) in enumerate(zip(rows, targets, strict=True)):
        mask[i, [index[k] for k in r]] = True
        found = [index[k] for k, v in r.items() if v == tuple(t)]
        if len(found) != 1:
            raise ValueError("Training label not reachable")
        ids.append(found[0])
    return list(map(list, keys)), mask, torch.tensor(ids)


class Head(torch.nn.Module):
    def __init__(self, visual, layout, classes):
        super().__init__()
        nn = torch.nn

        def branch(width):
            return nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.GELU())

        self.visual = branch(visual)
        self.layout = branch(layout)
        self.output = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, classes))

    def forward(self, x, z):
        return self.output(torch.cat([self.visual(x), self.layout(z)], 1))


def make(sizes):
    torch.manual_seed(reg.SEED)
    return Head(*sizes)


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
            logits = net(x[idx], layout[idx]).masked_fill(~mask[idx], -torch.inf)
            loss = torch.nn.functional.cross_entropy(logits, targets[idx])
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
    classes, mask, targets = supervision(bank, y, labels["typed"])
    layout = encode(y, direct)
    sizes = [x.shape[1], layout.shape[1], len(classes)]
    summary = {
        "sizes": sizes,
        "ambiguous": int((mask.sum(1) > 1).sum()),
        "max_support": int(mask.sum(1).max()),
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
