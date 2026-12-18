"""Train equal-width boundary and link classifiers with local directed seam roles."""

import argparse
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from read_bundle_roles import flip
from seam_fragments import signature
from train_typed_links import (
    FIT,
    SEED,
    Slots,
    backbone,
    batches,
    label_row,
    marginal_loss,
    order_hash,
    protocol,
)

SPEC = Path("docs/boundary-roles.md")
ARMS = ("latent", "program", "measured")
LABELS = {"program": "program.npy", "measured": "geometry.npy"}


def stamp(data, plain, cfg):
    old = protocol(data, plain, cfg)
    m = read(data / "protocol.json")
    if m["pilot"] or any(
        digest(data / name) != m["files"][name] for name in LABELS.values()
    ):
        raise ValueError("Changed label source")
    return {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "helpers": {
            **old["helpers"],
            **signature(("train_typed_links", "read_bundle_roles")),
        },
        "base": old,
        "paired": cfg["paired"],
        "sources": {k: m["files"][v] for k, v in LABELS.items()},
    }


def annotate(keys, choices, tokens, labels):
    ports = {}
    by_key = dict(zip(keys, choices, strict=True))
    for key, types, logs in label_row(keys, choices, tokens, labels):
        roles = tuple(c - 2 if c > 4 else c for c in types)
        for (i, j, flag), c in zip(by_key[key], roles, strict=True):
            for side, (p, t) in enumerate(zip(key, (i, j), strict=True)):
                if (p, t) in ports:
                    raise ValueError("Duplicate endpoint")
                ports[p, t] = flip(c, side ^ (flag // 2))
        yield key, roles, logs
    for k, v in by_key.items():
        if len(k) == 1 and v:
            yield k, tuple(ports.pop((k[0], i)) for i, z in enumerate(v) if z), None
    if ports:
        raise ValueError("Missing panel")


def expand(keys, vocab, y, offsets, seq, labels):
    sizes = list(map(len, vocab))
    starts = np.cumsum([0] + sizes)
    positions = {k: i for i, k in enumerate(keys)}
    ids = y.numpy()
    local = ids - starts[:-1]
    obs = defaultdict(lambda: defaultdict(list))
    for r, (a, b) in enumerate(pairwise(offsets)):
        choices = [v[j] for v, j in zip(vocab, local[r], strict=True)]
        for k, roles, logs in annotate(keys, choices, seq[a:b], labels[a:b]):
            g = positions[k]
            obs[int(ids[r, g])][roles].append((r, logs))
    menu = []
    target = np.full_like(ids, -1)
    links = 0
    for g, (a, b) in enumerate(pairwise(starts)):
        for p in range(a, b):
            if p == a:
                target[ids[:, g] == a, g] = len(menu)
                menu.append([p, [], [], int(sum(ids[:, g] == a))])
                continue
            if not obs[p]:
                raise ValueError("Option without occurrences")
            for roles, items in sorted(obs[p].items()):
                rows, logs = zip(*items, strict=True)
                target[list(rows), g] = len(menu)
                if len(keys[g]) == 2:
                    links += len(roles) * len(rows)
                    median = np.median(logs, axis=0).tolist()
                else:
                    median = []
                menu.append([p, list(roles), median, len(rows)])
    if np.any(target < 0) or not np.array_equal(
        np.array([v[0] for v in menu])[target], ids
    ):
        raise ValueError("Structural labels changed")
    return menu, torch.from_numpy(target), links


def aliases(sizes, menus):
    counts = {
        k: np.bincount([e[0] for e in v], minlength=sum(sizes))
        for k, v in menus.items()
    }
    counts["latent"] = np.ones(sum(sizes), dtype=int)
    repeat = np.maximum.reduce(list(counts.values()))
    width = np.add.reduceat(repeat, np.cumsum([0] + sizes[:-1])).tolist()
    alias = {}
    for arm, ns in counts.items():
        if np.any(ns < 1):
            raise ValueError("Missing source option")
        alias[arm] = torch.cat(
            [
                int(a) + torch.arange(int(m)) % int(n)
                for a, m, n in zip(np.cumsum(ns) - ns, repeat, ns, strict=True)
            ]
        )
        if len(alias[arm]) != sum(width) or torch.bincount(alias[arm]).min() < 1:
            raise ValueError("Incomplete alias")
    return width, alias


def fit(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    n = 128 if first else 10000
    if (
        len(x) != 10000
        or len(cfg["orders"]) != 18
        or digest(root.parent / "fit/all/done.json") != FIT
    ):
        raise ValueError("Invalid training set")
    out = root / "boundary_role_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp(data, plain, cfg))
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != h or pilot["n"] != 128:
            raise ValueError("Missing pilot")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    menus = {}
    targets = {"latent": y}
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        seq = z["steps"][:, 0]
    for arm, file in LABELS.items():
        menus[arm], targets[arm], count = expand(
            keys, vocab, y, offsets, seq, np.load(data / file, allow_pickle=False)
        )
        print(arm, len(menus[arm]), count, flush=True)
        if not first and count != 301662:
            raise ValueError("Lost stitches")
    sizes = list(map(len, vocab))
    width, alias = aliases(sizes, menus)
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    path = out / ("first" if first else "all")
    path.mkdir(exist_ok=True)
    fits = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        model = Slots(x.size(1), [range(w) for w in width])
        params = sum(p.numel() for p in model.parameters())
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        hist = []
        for epoch, check in enumerate(orders):
            chunks = batches(offsets, epoch)
            if order_hash(chunks) != check:
                raise ValueError("Batch drift")
            total = 0
            for idx in chunks:
                opt.zero_grad(set_to_none=True)
                loss = marginal_loss(
                    model,
                    x[idx],
                    targets[arm][idx],
                    alias[arm],
                    sum(sizes) if arm == "latent" else len(menus[arm]),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += float(loss.detach()) * len(idx)
            lr.step()
            hist.append(total / n)
            print(arm, epoch + 1, hist[-1], flush=True)
        file = path / (arm + ".pt")
        if file.exists():
            prev = torch.load(file, weights_only=True, map_location="cpu")
            if any(not torch.equal(t, prev[k]) for k, t in model.state_dict().items()):
                raise ValueError("Different fit")
        else:
            torch.save(model.state_dict(), file)
        fits[arm] = {"loss": hist, "weights": digest(file)}
    record_json(
        path / "done.json",
        {
            "source": h,
            "n": n,
            "keys": keys,
            "vocab": vocab,
            "menus": menus,
            "width": width,
            "orders": orders,
            "fits": fits,
            "params": params,
        },
    )
    print(sum(sizes), sum(width), params, digest(path / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    fit(**vars(p.parse_args()))
