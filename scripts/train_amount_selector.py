"""Learn conditional 3 mm coverage within frozen, typed seam bundles."""

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from amount_resolution import catalog
from anonymous_pattern import FREE
from boundary_bundles import train_rows
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_reachable_vertex import lengths
from train_typed_links import SEED, backbone, batches, label_row, order_hash

ARMS = ("image", "shuffle")
POLICIES = ("frequency", *ARMS)


def span(steps, values):
    active = steps[:, 0] >= FREE
    a = np.flatnonzero(active)
    end = np.flatnonzero(~active)
    starts = np.r_[0, end[:-1] + 1]
    if end[-1] != len(active) - 1 or np.any(end - starts < 3):
        raise ValueError("Bad contours")
    nxt = np.arange(len(steps)) + 1
    nxt[end - 1] = starts
    xy = torch.as_tensor(values, dtype=torch.double).sinh()
    out = np.zeros(len(steps))
    for ix in np.array_split(a, 1 + len(a) // 32768):
        k = torch.as_tensor(steps[ix, -1], dtype=torch.long)
        if not ((k >= 0) & (k <= 3)).all():
            raise ValueError("Wrong curve")
        out[ix] = lengths(
            120 * (xy[nxt[ix], :2] - xy[ix, :2]), k, 60 * xy[ix, 2:6]
        ).numpy()
    if not np.isfinite(out).all() or (out < 0).any():
        raise ValueError("Invalid length")
    return out


def receiver(k, bundle, start, t, c):
    i, j, flag = bundle[t]
    p = (start[k[0]] + i, start[k[1]] + j)
    # Bundle is sorted by named endpoint. Codes use the original stitch order.
    donor = ((c - 1) % 2) ^ (flag // 2)
    return p[1 - donor]


def collect(keys, vocab, y, offsets, steps, values, lab):
    width = np.cumsum([0] + list(map(len, vocab)))
    by_key = {k: i for i, k in enumerate(keys)}
    sizes = span(steps[: offsets[-1]], values[: offsets[-1]])
    cases = defaultdict(list)
    for i, (a, b) in enumerate(itertools.pairwise(offsets)):
        selected = [opts[j] for opts, j in zip(vocab, y[i] - width[:-1], strict=True)]
        start = {}
        cursor = a
        for k, choice in zip(keys, selected, strict=True):
            if len(k) == 1 and choice:
                start[k[0]] = cursor
                cursor += 1 + len(choice)
        if cursor != b:
            raise ValueError("Wrong token range")
        for k, types, logs in label_row(keys, selected, steps[a:b, 0], lab[a:b]):
            g = by_key[k]
            for pos, c in enumerate(types):
                if c:
                    idx = receiver(k, selected[g], start, pos, c)
                    cases[int(y[i, g]), types, pos].append((i, logs[pos], sizes[idx]))
    return cases


def hit_table(c, logs, size):
    levels = catalog(c, logs)
    options = levels[3]
    median = levels[0][0]
    ratio = np.exp(np.array(logs, dtype=float))
    target = ratio - int(c < 3)
    z = np.array([v[2] for v in options])
    hits = np.abs(target[:, None] - z) * np.array(size)[:, None] <= 3 * ratio[:, None]
    return z.tolist(), options.index(median), hits


def prepare(cases, n, bank=None):
    records = []
    rows = [[] for _ in range(n)]
    hit = []
    alt = []
    offsets = [0]
    rng = np.random.default_rng(SEED + 1)
    visits = 0
    for (h, types, pos), examples in sorted(cases.items()):
        ids, logs, size = zip(*examples, strict=True)
        visits += len(ids)
        c = types[pos]
        if bank is not None:
            (entry,) = [e for e in bank[h] if tuple(e[0]) == types]
            if len(ids) != entry[2] or np.median(logs) != entry[1][pos]:
                raise ValueError("Training catalog changed")
        z, mid, hits = hit_table(c, logs, size)
        if len(z) == 1:
            continue
        if not (len(z) <= 15 and len(set(ids)) == len(ids)):
            raise ValueError("Nonunique address")
        prior = hits.sum(0)
        records.append(
            {
                "h": h,
                "types": list(types),
                "pos": pos,
                "values": z,
                "middle": mid,
                "n": len(ids),
                "hits": prior.tolist(),
            }
        )
        shuffled = hits[rng.permutation(len(ids))]
        if not np.array_equal(prior, shuffled.sum(0)):
            raise ValueError("Changed prior")
        weight = 1 / len(z)
        for j, i in enumerate(ids):
            rows[i].append((offsets[-1], len(z), len(hit), weight))
            hit.extend(hits[j])
            alt.extend(shuffled[j])
        offsets.append(offsets[-1] + len(z))
    original = torch.tensor(np.array(hit, dtype=np.float32))
    random = torch.tensor(np.array(alt, dtype=np.float32))
    summary = {
        "numeric": visits,
        "variable": sum(map(len, rows)),
        "fields": len(records),
        "width": offsets[-1],
        "changed_hits": int((original != random).sum()),
    }
    if not summary["variable"]:
        raise ValueError("No amount supervision")
    return records, rows, {"image": original, "shuffle": random}, summary


def prior(records):
    return torch.tensor(
        [math.log((t + 0.5) / (v["n"] - t + 0.5)) for v in records for t in v["hits"]]
    )


def select(rec, z):
    vals = rec["values"]
    mid = vals[rec["middle"]]
    if len(vals) != len(z) or not np.isfinite(z).all():
        raise ValueError("Invalid scores")
    return min(range(len(z)), key=lambda j: (-float(z[j]), abs(vals[j] - mid), vals[j]))


class Predictor(nn.Module):
    def __init__(self, dim, records):
        super().__init__()
        self.register_buffer("offset", prior(records))
        self.encoder = nn.Sequential(
            nn.Linear(dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.weights = nn.Parameter(torch.zeros(len(self.offset), 64))

    def forward(self, x):
        return F.linear(self.encoder(x), self.weights, self.offset)


def pack(rows):
    take = []
    bounds = [0]
    for i, parts in enumerate(rows):
        for j, n, k, w in parts:
            take.extend(
                (i, c, t, w)
                for c, t in zip(range(j, j + n), range(k, k + n), strict=True)
            )
        bounds.append(len(take))
    _, col, src, weight = np.array(take).T
    return (
        np.array(bounds),
        torch.tensor(col, dtype=torch.long),
        torch.tensor(src, dtype=torch.long),
        torch.tensor(weight, dtype=torch.float32),
    )


def fit(x, records, rows, labels, offsets, orders, k):
    torch.manual_seed(SEED)
    net = Predictor(x.size(1), records)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    b, col, src, wt = pack(rows)
    target = labels[src]
    hist = []
    for e, h in enumerate(orders):
        chunks = batches(offsets, e)
        if order_hash(chunks) != h:
            raise ValueError("Changed training order")
        total = 0.0
        seen = 0
        for idx in chunks:
            counts = b[idx + 1] - b[idx]
            if not counts.sum():
                continue
            r = torch.from_numpy(np.repeat(np.arange(len(idx)), counts))
            t = torch.from_numpy(
                np.concatenate([np.arange(b[i], b[i + 1]) for i in idx])
            )
            opt.zero_grad(set_to_none=True)
            scores = net(x[idx])[r, col[t]]
            loss = (
                F.binary_cross_entropy_with_logits(
                    scores, target[t], weight=wt[t], reduction="sum"
                )
                / wt[t].sum()
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * float(wt[t].sum())
            seen += float(wt[t].sum())
        sched.step()
        if abs(seen - sum(map(len, rows))) > 0.1:
            raise ValueError("Lost training fields")
        hist.append(total / seen)
        print(k, e + 1, hist[-1], flush=True)
    return net, hist


def protocol(data, plain, cfg, root):
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "amount_resolution",
                "train_typed_links",
                "boundary_bundles",
                "train_anonymous",
                "train_reachable_vertex",
                "train_pair_readout",
                "read_bundle_roles",
                "train_remaining_counts",
            )
        ),
        "plan": digest(Path("docs/amount-selection.md")),
        "data": digest(data / "protocol.json"),
        "plain": digest(plain / "done.json"),
        "typed": digest(root / "typed_fit/all/done.json"),
        "paired": cfg["paired"],
        "seed": SEED,
    }


def train(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    n = 128 if first else 10000
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    typed = read(root / "typed_fit/all/done.json")
    if not (
        len(x) == 10000
        and len(cfg["orders"]) == 18
        and typed["orders"] == cfg["orders"]
        and digest(data / "program.npy")
        == read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Wrong base")
    if not first and json.loads(json.dumps([keys, vocab])) != [
        typed["keys"],
        typed["vocab"],
    ]:
        raise ValueError("Wrong dictionary")
    out = root / "number_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", protocol(data, plain, cfg, root))
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Changed pilot")
    folder = out / ("first" if first else "all")
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        cases = collect(
            keys,
            vocab,
            y.numpy(),
            offsets,
            a["steps"],
            a["values"],
            np.load(data / "program.npy", allow_pickle=False),
        )
    records, rows, targets, stats = prepare(cases, n, None if first else typed["bank"])
    print(n, stats, flush=True)
    folder.mkdir()
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    fits = {}
    for arm in ARMS:
        net, hist = fit(x, records, rows, targets[arm], offsets, orders, arm)
        path = folder / (arm + ".pt")
        torch.save(net.state_dict(), path)
        fits[arm] = {
            "hash": digest(path),
            "history": hist,
            "parameters": sum(p.numel() for p in net.parameters()),
        }
    record_json(
        folder / "done.json",
        {
            "n": n,
            "source": h,
            "records": records,
            "orders": orders,
            "fits": fits,
            "stats": stats,
        },
    )
    print("finished", n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
