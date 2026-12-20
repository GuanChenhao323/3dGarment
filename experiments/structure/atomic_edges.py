"""Learn edge existence, sewing status and typed single-link probabilities."""

import argparse
import itertools
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import compile_actions
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from torch import nn
from train_typed_links import (
    SEED,
    Slots,
    backbone,
    batches,
    label_row,
    order_hash,
    pool,
    train_rows,
)

from experiments.structure import recurring_structures as base

SPEC = Path("docs/atomic-edges.md")
STUDY = "atomic_fit"
ARMS = ("free", "marginal", "shuffled")
BASE = base.BASE
original = base.original


def stamp(data, plain, cfg):
    return {
        "code": digest(Path(__file__)),
        "source": digest(Path(base.__file__)),
        "protocol": base.stamp(data, plain, cfg)["protocol"],
        "spec": digest(SPEC),
        "original": BASE,
        "torch": str(torch.__version__),
    }


def compile_row(slots, states, atoms):
    selected = {}
    sewn = set()
    for p, lo, hi in slots:
        row = states[lo:hi].tolist()
        n = sum(v != 0 for v in row)
        if not all(v in (0, 1, 2) for v in row) or any(row[n:]) or n in (1, 2):
            raise ValueError("Invalid prefix")
        if n:
            selected[p,] = tuple(v - 1 for v in row[:n])
            sewn.update((p, i) for i, v in enumerate(row) if v == 2)
    for p, q, i, j, f in atoms:
        for a in ((p, i), (q, j)):
            if a not in sewn:
                raise ValueError("Invalid partner")
            sewn.remove(a)
        selected.setdefault((p, q), []).append((i, j, f))
    if sewn:
        raise ValueError("Unpaired edge")
    for k, links in selected.items():
        if len(k) == 2:
            selected[k] = tuple(sorted(links))
    return selected, compile_actions(selected)


def prepare(keys, vocab, y, offsets, seq, labels):
    slots = []
    at = 0
    for k, v in zip(keys, vocab, strict=True):
        if len(k) == 1:
            width = max(map(len, v))
            slots.append([k[0], at, at + width])
            at += width
    states = np.zeros((len(y), at), np.int64)
    groups = defaultdict(list)
    starts = np.cumsum([0] + list(map(len, vocab)))[:-1]
    for n, (a, b) in enumerate(itertools.pairwise(offsets)):
        v = [opts[h] for opts, h in zip(vocab, y[n].numpy() - starts, strict=True)]
        selected = dict(zip(keys, v, strict=True))
        for p, lo, hi in slots:
            mask = selected[p,]
            if mask:
                states[n, lo : lo + len(mask)] = np.asarray(mask) + 1
        atoms = []
        for k, roles, values in label_row(keys, v, seq[a:b], labels[a:b]):
            for item, r, t in zip(selected[k], roles, values, strict=True):
                atom = (*k, *item)
                atoms.append(atom)
                groups[atom].append((n, r, t))
        result, actions = compile_row(slots, states[n], atoms)
        if actions != seq[a:b].tolist() or result != {
            k: o for k, o in selected.items() if o
        }:
            raise ValueError("Compilation drift")
    bank = []
    rng = np.random.default_rng(SEED + 1)
    width = int((states == 2).sum(1).max()) // 2
    train = np.full((len(y), width), -1, dtype=np.int64)
    perm = train.copy()
    count = Counter()
    start = 0
    for atom in sorted(groups):
        items = groups[atom]
        by_role = defaultdict(list)
        for _, r, t in items:
            by_role[r].append(t)
        ids = {r: start + i for i, r in enumerate(sorted(by_role))}
        v = [
            [r, float(np.median(by_role[r])), len(by_role[r])] for r in sorted(by_role)
        ]
        start += len(v)
        bank.append([list(atom), v])
        shuffled = rng.permutation([r for _, r, _ in items])
        for (n, r, _), s in zip(items, shuffled, strict=True):
            train[n, count[n]] = ids[r]
            perm[n, count[n]] = ids[s]
            count[n] += 1
    if not (
        np.array_equal((states == 2).sum(1), 2 * (train >= 0).sum(1))
        and np.array_equal(np.bincount(train[train >= 0]), np.bincount(perm[perm >= 0]))
    ):
        raise ValueError("Unbalanced labels")
    info = {
        "states": at,
        "panels": len(slots),
        "edges": int((states != 0).sum()),
        "stitches": int((train >= 0).sum()),
        "changed": int((train != perm).sum()),
        "atoms": len(bank),
        "classes": start,
    }
    x = torch.from_numpy(train)
    return (
        {"slots": slots, "bank": bank},
        torch.from_numpy(states),
        {"free": x, "marginal": x, "shuffled": torch.from_numpy(perm)},
        info,
    )


class Vocabulary:
    def __init__(self, book):
        self.slots = book["slots"]
        self.bank = book["bank"]
        self.width = self.slots[-1][2]
        self.atoms = [tuple(t) for t, _ in self.bank]
        pos = {p: lo for p, lo, _ in self.slots}
        ends = np.array([[pos[p] + i, pos[q] + j] for p, q, i, j, _ in self.atoms])
        self.ends = ends
        self.parent = torch.repeat_interleave(
            torch.arange(len(ends)), torch.tensor([len(v) for t, v in self.bank])
        )
        self.idx = torch.arange(len(ends)).repeat_interleave(2)
        ids, inv = np.unique(ends.ravel(), return_inverse=True)
        self.ports = torch.from_numpy(inv.reshape(-1)).long()
        self.live = len(ids)

    def scores(self, z):
        mass = pool(z, self.parent, len(self.bank))
        total = pool(mass[:, self.idx], self.ports, self.live)
        debit = total[:, self.ports].reshape(len(z), -1, 2).mean(-1)
        return mass - debit, z - debit[:, self.parent]


class Edges(nn.Module):
    def __init__(self, dim, c):
        super().__init__()
        self.net = Slots(dim, [range(c.width * 3 + len(c.parent))]).net
        self.c = c

    def forward(self, x):
        a = self.net(x)
        m = self.c.width * 3
        return a[:, :m].reshape(len(x), -1, 3), a[:, m:]

    def loss(self, x, y, t, marginal):
        states, z = self(x)
        mass, typed = self.c.scores(z)
        i, j = torch.where(t >= 0)
        v = t[i, j]
        links = mass[i, self.c.parent[v]] if marginal else typed[i, v]
        ce = nn.functional.cross_entropy(
            states.reshape(-1, 3), y.flatten(), reduction="sum"
        )
        return (ce - links.sum()) / len(x)


def fit_arm(x, t, meta, offsets, arm, c, roles):
    torch.manual_seed(SEED)
    net = Edges(x.size(1), c)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(meta["orders"]), eta_min=0.0003
    )
    history = []
    for epoch, check in enumerate(meta["orders"]):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != check:
            raise ValueError("Batch drift")
        total = 0.0
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[idx], t[idx], roles[idx], arm == "marginal")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        scheduler.step()
        history.append(total / meta["n"])
        print(arm, epoch + 1, round(history[-1], 6), flush=True)
    return net.state_dict(), history


def train(features, data, serial, plain, root, paired, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    part = "first" if first else "all"
    n = 128 if first else 10000
    meta = original(root, part)
    out = root / STUDY
    path = out / part
    path.mkdir(parents=True, exist_ok=True)
    label = stamp(data, plain, cfg)
    record_json(out / "protocol.json", label)
    h = digest(out / "protocol.json")
    if (
        meta["n"] != n
        or read(root / "typed_fit/protocol.json") != label["protocol"]
        or len(x) != 10000
        or meta["orders"] != (meta["orders"][:2] if first else cfg["orders"])
    ):
        raise ValueError("Source mismatch")
    if not first:
        p = read(out / "first/done.json")
        if p["source"] != h or p["stitches"] <= 0 or len(p["fits"]) != 3:
            raise ValueError("Missing pilot")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Training labels changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        book, states, targets, info = prepare(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if not first and [info[k] for k in ("panels", "states", "stitches", "atoms")] != [
        75,
        490,
        301662,
        2318,
    ]:
        raise ValueError("Cohort drift")
    c = Vocabulary(book)
    record_json(path / "book.json", book)
    print(part, info, flush=True)
    fits = {}
    for arm in ARMS:
        f = path / (arm + ".pt")
        receipt = path / (arm + ".json")
        if receipt.exists():
            rec = read(receipt)
            if rec["source"] != h or digest(f) != rec["weights"] or rec["info"] != info:
                raise ValueError("Stale fit")
        else:
            state, hist = fit_arm(x, states, meta, offsets, arm, c, targets[arm])
            if f.exists():
                old = torch.load(f, map_location="cpu", weights_only=True)
                if any(not torch.equal(v, old[k]) for k, v in state.items()):
                    raise ValueError("Conflict")
            else:
                torch.save(state, f)
            rec = {"source": h, "weights": digest(f), "loss": hist, "info": info}
            record_json(receipt, rec)
        print(arm, rec["info"], flush=True)
        fits[arm] = rec
    record_json(
        path / "done.json",
        {
            "source": h,
            "base": BASE[part],
            "fits": fits,
            "book": digest(path / "book.json"),
            **info,
        },
    )
    print(part, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
