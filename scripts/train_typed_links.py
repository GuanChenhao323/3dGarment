"""Fit matched image planners with latent, shuffled or declared bundle operations."""

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, OPEN
from boundary_bundles import config, train_rows
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import FIT
from seam_fragments import signature
from train_aligned_quotas import Slots
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_remaining_counts import order_hash

ARMS = ("typed", "shuffled", "marginal")


def split_label(c, r):
    if (
        not math.isfinite(r)
        or c not in range(5)
        or r < 0
        or (not c and r)
        or (c >= 3 and math.exp(r) < 1.1 - 1e-6)
    ):
        raise ValueError("Invalid declaration")
    return int(c) + 2 * int(c >= 3 and math.exp(r) > 1.1 + 1e-6)


def label_row(keys, values, tokens, labels):
    start = {}
    cursor = 0
    for key, choice in zip(keys, values, strict=True):
        if len(key) == 1 and choice:
            start[key[0]] = cursor
            cursor += len(choice) + 1
    if cursor != len(tokens) or len(tokens) != len(labels):
        raise ValueError("Different sequence")
    seen = set()
    for key, choice in zip(keys, values, strict=True):
        if len(key) != 2 or not choice:
            continue
        types = []
        logs = []
        for i, j, flag in choice:
            pos = start[key[0]] + i
            if (
                pos in seen
                or tokens[pos] != OPEN + flag
                or tokens[start[key[1]] + j] < CLOSE
            ):
                raise ValueError("Unbound link")
            seen.add(pos)
            c, r = map(float, labels[pos])
            types.append(split_label(c, r))
            logs.append(r)
        yield key, tuple(types), logs
    if seen != set(np.flatnonzero((tokens >= OPEN) & (tokens < CLOSE))):
        raise ValueError("Missing declarations")


def refine(keys, vocab, y, offsets, seq, labels):
    starts = np.cumsum([0] + list(map(len, vocab)))
    index = {k: i for i, k in enumerate(keys)}
    local = y.numpy() - starts[:-1]
    options = defaultdict(lambda: defaultdict(list))
    for i, (a, b) in enumerate(itertools.pairwise(offsets)):
        selected = [v[j] for v, j in zip(vocab, local[i], strict=True)]
        for k, t, r in label_row(keys, selected, seq[a:b], labels[a:b]):
            g = index[k]
            options[int(y[i, g])][t].append((i, r))
    rng = np.random.default_rng(SEED + 1)
    lookup = []
    shift = []
    width = []
    typed = y.clone()
    shuffled = y.clone()
    stats = {
        "bundles": 0,
        "ambiguous": 0,
        "stitches": 0,
        "variable_bundle_stitches": 0,
        "changed": 0,
    }
    for g, (a, b) in enumerate(itertools.pairwise(starts)):
        lo = len(shift)
        for v in range(a, b):
            choices = options.get(v)
            if not choices:
                if len(keys[g]) == 2 and v > a:
                    raise ValueError("Unused option")
                lookup.append([])
                shift.append(v)
                continue
            entries = []
            rows = []
            for t, cases in sorted(choices.items()):
                ids, logs = zip(*cases, strict=True)
                entries.append([list(t), np.median(logs, axis=0).tolist(), len(ids)])
                rows.extend(ids)
                typed[list(ids), g] = len(shift)
                shift.append(v)
                stats["stitches"] += len(t) * len(ids)
                if len(choices) > 1:
                    stats["variable_bundle_stitches"] += len(t) * len(ids)
            lookup.append(entries)
            stats["bundles"] += len(rows)
            if len(choices) > 1:
                stats["ambiguous"] += len(rows)
                shuffled[rows, g] = typed[rng.permutation(rows), g]
        width.append(len(shift) - lo)
    parent = torch.tensor(shift, dtype=torch.long)
    first = torch.tensor(np.cumsum([0] + [max(1, len(v)) for v in lookup[:-1]]))
    # Only the varying bundles were shuffled. Reindex all untouched options.
    fixed = torch.tensor([len(v) <= 1 for v in lookup])[y]
    shuffled = torch.where(fixed, first[y], shuffled)
    typed = torch.where(fixed, first[y], typed)
    if not (
        torch.equal(parent[typed], y)
        and torch.equal(parent[shuffled], y)
        and torch.equal(
            torch.bincount(typed.flatten()), torch.bincount(shuffled.flatten())
        )
    ):
        raise ValueError("Changed structural supervision")
    stats["changed"] = int((typed != shuffled).sum())
    return (
        lookup,
        width,
        parent,
        {"typed": typed, "shuffled": shuffled, "marginal": y},
        stats,
    )


def pool(z, parent, n):
    idx = parent.expand(len(z), -1)
    peak = z.new_full((len(z), n), -torch.inf).scatter_reduce_(
        1, idx, z.detach(), "amax"
    )
    mass = torch.zeros_like(peak).scatter_add_(1, idx, (z - peak.gather(1, idx)).exp())
    return peak + mass.log()


def marginal_loss(model, x, y, parent, n):
    z = model.net(x)
    model.group.expand(len(x), -1)
    norm = pool(z, model.group, y.shape[1])
    child = pool(z, parent, n)
    return (norm - child.gather(1, y)).sum(1).mean()


def protocol(data, plain, cfg):
    m = config(data, plain, cfg)
    return {
        "code": digest(Path(__file__)),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "boundary_bundles",
                    "train_serial_plain",
                    "plan_conditional_links",
                    "propose_bundle_graphs",
                )
            ),
        },
        "original": m,
        "fit": FIT,
        "plan": digest(Path("docs/typed-links.md")),
    }


def train(features, data, serial, plain, paired, root, first):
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
        raise ValueError("Different base")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Changed declarations")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, width, parent, targets, stats = refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    out = root / "typed_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", protocol(data, plain, cfg))
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != h or pilot["n"] != 128 or stats["stitches"] != 301662:
            raise ValueError("Check pilot or cohort")
    path = out / ("first" if first else "all")
    path.mkdir()
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    print(n, stats, len(bank), len(parent), flush=True)
    fits = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        model = Slots(x.size(1), [range(j) for j in width])
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        hist = []
        for epoch, check in enumerate(orders):
            chunks = batches(offsets, epoch)
            if order_hash(chunks) != check:
                raise ValueError("Changed batches")
            total = 0
            for idx in chunks:
                opt.zero_grad(set_to_none=True)
                t = targets[arm][idx]
                loss = (
                    marginal_loss(model, x[idx], t, parent, len(bank))
                    if arm == "marginal"
                    else model.loss(x[idx], t)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += float(loss.detach()) * len(idx)
            sched.step()
            hist.append(total / n)
            print(arm, epoch + 1, hist[-1], flush=True)
        p = path / (arm + ".pt")
        torch.save(model.state_dict(), p)
        fits[arm] = {"hash": digest(p), "loss": hist}
    record_json(
        path / "done.json",
        {
            "source": h,
            "n": n,
            "orders": orders,
            "fits": fits,
            "keys": keys,
            "vocab": vocab,
            "width": width,
            "bank": bank,
            "parent": parent.tolist(),
            "stats": stats,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
