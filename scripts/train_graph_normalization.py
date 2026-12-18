"""Keep fine slot losses and change only the normalization of graph supervision."""

import argparse
from pathlib import Path

import torch
from boundary_bundles import (
    SEED,
    Slots,
    backbone,
    batches,
    config,
    order_hash,
    train_rows,
)
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import FIT, Search
from seam_fragments import signature
from torch.nn import functional as F
from train_typed_links import pool

ARMS = ("local", "cache")
SPEC = Path("docs/graph-normalization.md")


def stamp(data, plain, cfg):
    base = config(data, plain, cfg)
    return {
        **base,
        "base": base["code"],
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "helpers": {
            **base["helpers"],
            **signature(
                (
                    "propose_bundle_graphs",
                    "decode_boundary_bundles",
                    "train_typed_links",
                    "plan_conditional_links",
                    "anonymous_pattern",
                )
            ),
        },
    }


class Catalog:
    def __init__(self, search, y):
        self.parent = torch.as_tensor(search.codes, dtype=torch.long)
        self.n = int(self.parent.max()) + 1
        self.cats = self.parent[y]
        self.keys, self.target = torch.unique(self.cats, dim=0, return_inverse=True)
        self.cache = torch.zeros(len(self.keys), self.n).scatter_(1, self.keys, 1.0)
        if not (self.cache.sum(1) == y.size(1)).all():
            raise ValueError("Category collision")
        self.group = torch.as_tensor(search.groups, dtype=torch.long)

    def losses(self, z, y, idx, arm):
        u = pool(z, self.parent, self.n)
        normal = pool(z, self.group, y.size(1))
        fine = (normal - z.gather(1, y)).sum(1).mean()
        if arm == "local":
            aux = (normal - u.gather(1, self.cats[idx])).sum(1).mean()
        elif arm == "cache":
            aux = F.cross_entropy(u @ self.cache.T, self.target[idx])
        else:
            raise ValueError("Unknown objective")
        return fine, aux


def train(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    out = root / "normalization_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp(data, plain, cfg))
    h = digest(out / "protocol.json")
    if (
        len(x) != 10000
        or len(cfg["orders"]) != 18
        or digest(root.parent / "fit/all/done.json") != FIT
    ):
        raise ValueError("Wrong cohort")
    if not first:
        m = read(out / "first/done.json")
        if (
            m["source"] != h
            or m["n"] != 128
            or len(m["orders"]) != 2
            or set(m["fits"]) != set(ARMS)
        ):
            raise ValueError("Missing pilot")
    n = 128 if first else 10000
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    cat = Catalog(Search(keys, vocab), y)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if first else cfg["orders"]
    )
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    fits = {}
    print(n, len(cat.keys), cat.n, flush=True)
    for arm in ARMS:
        torch.manual_seed(SEED)
        model = Slots(x.size(1), vocab)
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        hist = []
        for e, check in enumerate(orders):
            chunks = batches(offsets, e)
            if order_hash(chunks) != check:
                raise ValueError("Drift")
            sums = [0.0, 0.0]
            for idx in chunks:
                opt.zero_grad(set_to_none=True)
                losses = cat.losses(model.net(x[idx]), y[idx], idx, arm)
                sum(losses).backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                for j, v in enumerate(losses):
                    sums[j] += float(v.detach()) * len(idx)
            lr.step()
            hist.append([s / n for s in sums])
            print(arm, e + 1, hist[-1], flush=True)
        file = folder / (arm + ".pt")
        if file.exists():
            old = torch.load(file, weights_only=True, map_location="cpu")
            if any(not torch.equal(v, old[k]) for k, v in model.state_dict().items()):
                raise ValueError("Changed fit")
        else:
            torch.save(model.state_dict(), file)
        fits[arm] = {"weights": digest(file), "loss": hist}
    record_json(
        folder / "done.json",
        {
            "source": h,
            "n": n,
            "orders": orders,
            "keys": keys,
            "vocab": vocab,
            "catalog": cat.keys.tolist(),
            "fits": fits,
        },
    )
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
