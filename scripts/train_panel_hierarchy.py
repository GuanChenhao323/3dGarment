"""Give each conditional panel decision its own normalized probability."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import SEED, Slots, backbone, batches, order_hash, train_rows
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_interface_swaps import FIT, combine, local
from train_mask_degrees import log_parts

SPEC = Path("docs/panel-hierarchy.md")
BASE = {
    "first": "740d2f8eb80aa50022e1c078a6c13f1e559afb0cb24a15510907a69ecec52598",
    "all": "958e726c7dd50e3e8ca344820777d90b4f4102390907fa7692be176894a046a4",
}
ARMS = ("degree", "size", "random")


def tree(masks, mode, rng):
    """A leaf is a vocabulary index. Internal nodes are tuples of children."""
    if (
        mode not in ARMS
        or len(masks) < 2
        or masks[0]
        or any(not m or not set(m) <= {0, 1} for m in masks[1:])
    ):
        raise ValueError("Invalid panel masks")
    if len(set(map(tuple, masks))) != len(masks):
        raise ValueError("Repeated leaf")
    groups = {}
    order = list(range(1, len(masks)))
    if mode == "random":
        rng.shuffle(order)
    for m, i in zip(masks[1:], order, strict=True):
        a, b = (len(m), sum(m)) if mode == "size" else (sum(m), len(m))
        groups.setdefault(a, {}).setdefault(b, []).append(i)

    def branch(seq):
        seq = tuple(seq)
        return seq[0] if len(seq) == 1 else seq

    present = branch(
        branch(branch(row[b]) for b in sorted(row)) for _, row in sorted(groups.items())
    )
    return (0, present)


class Hierarchy(torch.nn.Module):
    """Use L-1 raw scores for L leaves and sum log probabilities along each path."""

    def __init__(self, panels, mode):
        super().__init__()
        self.width = sum(map(len, panels))
        paths = [None] * self.width
        rng = np.random.default_rng(SEED + 1)
        edges = []
        groups = []
        count = 0

        def visit(node, path):
            nonlocal col, count
            if isinstance(node, int):
                paths[start + node] = path
                return
            n = len(node)
            off = len(groups)
            groups.extend([count] * n)
            count += 1
            # Column j has j equal positive entries and one balancing entry.
            for j in range(1, n):
                val = 1 / math.sqrt(j * (j + 1))
                edges.extend((off + i, col, val) for i in range(j))
                edges.append((off + j, col, -j * val))
                col += 1
            for i, child in enumerate(node):
                visit(child, path + [off + i])

        start = 0
        for masks in panels:
            col = start
            visit(tree(masks, mode, rng), [])
            start += len(masks)
            if col != start - 1:
                raise ValueError("Wrong number of contrasts")
        if any(not p or len(p) > 4 for p in paths):
            raise ValueError("Missing or deep path")
        i, j, x = zip(*edges, strict=True)
        w = torch.sparse_coo_tensor([i, j], x, (len(groups), self.width)).coalesce()
        self.register_buffer("basis", w, persistent=False)
        self.register_buffer("group", torch.tensor(groups), persistent=False)
        self.register_buffer(
            "path",
            torch.tensor([p + [len(groups)] * (4 - len(p)) for p in paths]),
            persistent=False,
        )
        self.branches = count

    def forward(self, raw):
        b = torch.sparse.mm(self.basis, raw[:, : self.width].T).T
        _, center, logden = log_parts(b, self.group, self.branches)
        cond = center - logden[:, self.group]
        padded = torch.nn.functional.pad(cond, (0, 1))
        return torch.cat([padded[:, self.path].sum(-1), raw[:, self.width :]], dim=1)


def model(dim, keys, vocab, arm):
    n = sum(len(k) == 1 for k in keys)
    if not n or any(len(k) != 1 for k in keys[:n]):
        raise ValueError("Missing leading panel groups")
    torch.manual_seed(SEED)
    net = Slots(dim, vocab)
    net.net.append(Hierarchy(vocab[:n], arm))
    return net


def train(arm, x, y, keys, vocab, offsets, orders, folder, donors, lower):
    net = model(x.shape[1], keys, vocab, arm)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for e, h in enumerate(orders):
        blocks = batches(offsets, e)
        if order_hash(blocks) != h:
            raise ValueError("Training order changed")
        a, b = combine("vertical", x, y, donors[e], lower)
        total = 0
        for ids in blocks:
            opt.zero_grad(set_to_none=True)
            loss = net.loss(torch.cat((x[ids], a[ids])), torch.cat((y[ids], b[ids])))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(ids)
        history.append(total / len(x))
        sched.step()
        print(arm, e + 1, round(history[-1], 5), flush=True)
    path = folder / f"{arm}.pt"
    torch.save(net.state_dict(), path)
    return {
        "history": history,
        "weights": digest(path),
        "parameters": sum(p.numel() for p in net.parameters()),
    }


def run(features, data, serial, plain, paired, tower, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    split = "first" if first else "all"
    src = root / "swap_fit" / split
    if digest(src / "done.json") != BASE[split]:
        raise ValueError("Changed donors")
    prev = read(src / "done.json")
    if digest(src / "support.npz") != prev["support"]["archive"]:
        raise ValueError("Changed exchange indices")
    with np.load(src / "support.npz", allow_pickle=False) as z:
        donors = torch.from_numpy(z["donors"])
        lower = torch.from_numpy(z["lower"])
    _, _, cfg = backbone(features, data, serial, plain, "train")
    x, m, p = local(root, features, tower, "train", first)
    keys, vocab, y, offsets = train_rows(data, paired, cfg, len(x))
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    if not (
        prev["n"] == len(x) == (128 if first else 10000)
        and len(orders) == (2 if first else 18)
        and donors.shape == (len(orders), len(x))
        and len(lower) == len(keys)
        and p["paired"] == cfg["paired"]
        and orders == m["orders"]
        and json.loads(json.dumps([keys, vocab])) == [m["keys"], m["vocab"]]
    ):
        raise ValueError("Changed training inputs")
    out = root / "hierarchy_fit"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **p["helpers"],
            **signature(
                (
                    "train_interface_swaps",
                    "train_quadrant_plans",
                    "train_mask_degrees",
                    "train_aligned_quotas",
                    "boundary_bundles",
                )
            ),
        },
        "fit": FIT,
        "donors": BASE,
        "paired": cfg["paired"],
        "spec": digest(SPEC),
        "seed": SEED,
    }
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Missing pilot")
    folder = out / split
    folder.mkdir()
    fits = {
        k: train(k, x, y, keys, vocab, offsets, orders, folder, donors, lower)
        for k in ARMS
    }
    if any(
        t["parameters"] != prev["fits"]["vertical"]["parameters"] for t in fits.values()
    ):
        raise ValueError("Changed parameter count")
    record_json(folder / "done.json", {"source": h, "fits": fits, "n": len(x)})
    print("complete", len(x), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "tower", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
