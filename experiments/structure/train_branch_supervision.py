"""Isolate the conditional directed command signal on the local or global branch."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json

from experiments.structure import train_height_controls as ctrl

height, reg, make = ctrl.height, ctrl.reg, ctrl.make
SPEC = Path("docs/branch-supervision.md")
STUDY = "branch_supervision_fit"
ARMS = ("local", "global", "permuted")


def stamp(root, features, tower, cells, cfg):
    return {
        **ctrl.stamp(root, features, tower, cells, cfg),
        "control": digest(Path(ctrl.__file__)),
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
    }


class Directed:
    """Rows indexed by fine label, with identical-role refinements pooled."""

    def __init__(self, bank):
        den, num, group = [], [], []
        for values in bank:
            if not values:
                den.append([])
                num.append([])
                group.append(len(group))
                continue
            roles = [
                tuple(t - 2 if t in (5, 6) else t for t in types)
                for types, _, _ in values
            ]
            ids = list(range(len(group), len(group) + len(values)))
            for r in roles:
                same = [j for j, s in zip(ids, roles, strict=True) if r == s]
                den.append(ids if len(same) < len(ids) else [])
                num.append(same if len(same) < len(ids) else [])
                group.append(same[0])
        self.group = torch.tensor(group)
        self.live = torch.tensor([bool(v) for v in den])
        self.options = self.pad(den)
        self.matches = self.pad(num)

    @staticmethod
    def pad(rows):
        width = max(map(len, rows))
        return torch.tensor(
            [r + [-1] * (width - len(r)) for r in rows], dtype=torch.long
        )

    def loss(self, scores, y):
        i, j = torch.where(self.live[y])
        if not len(i):
            return scores.sum() * 0
        t = y[i, j]

        def logmass(table):
            ids = table[t]
            block = scores[i[:, None], ids]
            return torch.logsumexp(block.masked_fill(ids < 0, -torch.inf), 1)

        return (logmass(self.options) - logmass(self.matches)).sum() / len(y)


def losses(net, x, y, extra, index, arm):
    global_score = net.net.global_net(x)
    local_score = net.net.local(x)
    z = global_score + local_score
    group = net.group.expand(len(x), -1)
    shift = torch.full(y.shape, -torch.inf).scatter_reduce_(
        1, group, z.detach(), "amax"
    )
    logits = z - shift.gather(1, group)
    normal = torch.zeros_like(shift).scatter_add_(1, group, logits.exp())
    main = (normal.log() - logits.gather(1, y)).sum(1).mean()
    return main, index.loss(global_score if arm == "global" else local_score, extra)


def fit(path, arm, width, bands, x, y, offsets, orders, h, ref, extra, index):
    net = make(width, bands)
    init = reg.parameters(net)
    count = sum(p.numel() for p in net.parameters())
    if ref["fits"]["height"]["initial"] != init or ref["parameters"] != count:
        raise ValueError("Unmatched initialization")
    if not torch.equal(net.group[y], torch.arange(y.shape[1]).expand_as(y)):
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
    primary = []
    secondary = []
    for epoch, check in enumerate(orders):
        batches = reg.batches(offsets, epoch)
        if reg.order_hash(batches) != check:
            raise ValueError("Different training order")
        total = 0.0
        a = b = 0.0
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            if epoch == 0 and not hist and not total:
                with torch.random.fork_rng(devices=[]), torch.no_grad():
                    previous = net.loss(x[idx], y[idx])
            main, aux = losses(net, x[idx], y[idx], extra[idx], index, arm)
            if (
                epoch == 0
                and not hist
                and not total
                and not torch.equal(previous, main.detach())
            ):
                raise ValueError("Main loss drift")
            a += float(main.detach()) * len(idx)
            b += float(aux.detach()) * len(idx)
            loss = main + aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        primary.append(a / len(x))
        secondary.append(b / len(x))
        hist.append(total / len(x))
        print(arm, epoch + 1, hist[-1], flush=True)
    tmp = file.with_suffix(".pending")
    try:
        with tmp.open("xb") as f:
            torch.save(net.state_dict(), f)
        tmp.replace(file)
    finally:
        tmp.unlink(missing_ok=True)
    info = {
        **meta,
        "loss": hist,
        "main": primary,
        "aux": secondary,
        "hash": digest(file),
    }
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
    index = Directed(bank)
    truth = labels["typed"]
    perm = labels["shuffled"]
    if not torch.equal(parent[truth], y) or not torch.equal(
        torch.bincount(truth.flatten()), torch.bincount(perm.flatten())
    ):
        raise ValueError("Not a within-option permutation")
    extra = {
        "live": int(index.live[truth].sum()),
        "different": int((index.group[truth] != index.group[perm]).sum()),
        "groups": len(set(index.group.tolist())),
    }
    if not 0 < extra["different"] <= extra["live"]:
        raise ValueError("Empty auxiliary control")
    print(n, extra, flush=True)
    fits = {
        arm: fit(
            path,
            arm,
            width,
            bands,
            x,
            truth,
            offsets,
            ref["orders"],
            h,
            ref,
            perm if arm == "permuted" else truth,
            index,
        )
        for arm in ARMS
    }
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
            "extra": extra,
        },
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
