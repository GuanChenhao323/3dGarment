"""Generate sewing links using partner-independent, complementary edge roles."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from torch import nn
from train_typed_links import (
    SEED,
    Slots,
    backbone,
    batches,
    order_hash,
    pool,
    refine,
    train_rows,
)

from experiments.structure import recurring_structures as base

SPEC = Path("docs/edge-contracts.md")
STUDY = "edge_contract_fit"
ARMS = ("coupled", "separate", "shuffled")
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


def endpoints(key, option, roles):
    seen = set()
    for (i, j, flag), role in zip(option, roles, strict=True):
        if flag not in range(4):
            raise ValueError("Invalid order")
        a = base.swap(role) if flag >= 2 else role
        for p, h, c in ((key[0], i, a), (key[1], j, base.swap(a))):
            if (p, h) in seen:
                raise ValueError("Repeated address")
            seen.add((p, h))
            yield (p, h), c


class Contracts:
    def __init__(self, meta):
        self.parent = torch.tensor(meta["parent"])
        self.sizes = list(map(len, meta["vocab"]))
        self.group = torch.repeat_interleave(
            torch.arange(len(self.sizes)), torch.tensor(self.sizes)
        )
        ids = {}
        addr = []
        types = []
        options = []
        b = 0
        for key, vocab in zip(meta["keys"], meta["vocab"], strict=True):
            for option in vocab:
                entries = meta["bank"][b]
                if bool(entries) != (len(key) == 2 and bool(option)):
                    raise ValueError("Incomplete dictionary")
                unique = set()
                for entry in entries or [None]:
                    t = len(options)
                    options.append(b)
                    if not entry:
                        continue
                    roles = tuple(entry[0])
                    if roles in unique:
                        raise ValueError("Duplicate operation vector")
                    unique.add(roles)
                    for address, c in endpoints(key, option, roles):
                        addr.append(ids.setdefault(address, len(ids)) * 7 + c)
                        types.append(t)
                b += 1
        if self.parent.tolist() != options or len(self.group) != b:
            raise ValueError("Vocabulary drift")
        self.addr = torch.tensor(addr)
        self.types = torch.tensor(types)
        self.width = len(ids) * 7

    def labels(self, targets):
        rows = []
        for t in (targets["typed"], targets["shuffled"]):
            # Only enumerate the active bundles in this training split.
            n = len(t)
            lengths = torch.bincount(self.types, minlength=len(self.parent))
            start = torch.cumsum(lengths, 0) - lengths
            i, j = torch.where(lengths[t] > 0)
            a = t[i, j]
            counts = lengths[a]
            index = torch.arange(int(counts.sum())) + torch.repeat_interleave(
                start[a] - (counts.cumsum(0) - counts), counts
            )
            r = torch.repeat_interleave(i, counts)
            q = self.addr[index]
            if not torch.equal(self.types[index], torch.repeat_interleave(a, counts)):
                raise ValueError("Broken bundle order")
            y = torch.full((n, self.width // 7), -1, dtype=torch.long)
            y[r, q // 7] = q % 7
            if int((y >= 0).sum()) != len(r):
                raise ValueError("Duplicate training endpoint")
            rows.append((y, torch.bincount(q, minlength=self.width)))
        (y, h), (z, k) = rows
        if not torch.equal(h, k) or not torch.equal(y < 0, z < 0):
            raise ValueError("Shuffle changed endpoint marginals")
        return {"coupled": y, "separate": y, "shuffled": z}, {
            "active": int(h.sum()),
            "changed": int((y != z).sum()),
            "addresses": self.width // 7,
        }

    def terms(self, logp):
        L = logp.new_zeros(len(logp), len(self.parent))
        L.scatter_add_(1, self.types.expand(len(logp), -1), logp[:, self.addr])
        return L, pool(L, self.parent, len(self.group))


class Planner(nn.Module):
    def __init__(self, dim, contracts):
        super().__init__()
        self.c = contracts
        self.scores = Slots(dim, [range(j) for j in contracts.sizes]).net
        self.roles = nn.Linear(192, contracts.width)

    def forward(self, x):
        h = self.scores[:-1](x)
        return self.scores[-1](h), self.roles(h).view(len(x), -1, 7).log_softmax(
            -1
        ).flatten(1)

    def loss(self, x, y, roles, coupled):
        g, p = self(x)
        if coupled:
            g = g + 0.5 * self.c.terms(p)[1]
        norm = pool(g, self.c.group, y.shape[1])
        geom = (norm - g.gather(1, y)).sum()
        edge = nn.functional.nll_loss(
            p.reshape(-1, 7), roles.flatten(), ignore_index=-1, reduction="sum"
        )
        return (geom + 0.5 * edge) / len(x)


def fit_arm(x, t, meta, offsets, arm, c, roles):
    torch.manual_seed(SEED)
    net = Planner(x.size(1), c)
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
            loss = net.loss(x[idx], t[idx], roles[idx], arm != "separate")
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
        if p["source"] != h or p["active"] <= 0 or len(p["fits"]) != 3:
            raise ValueError("Missing pilot")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Training labels changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, width, parent, targets, stats = refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if json.loads(json.dumps([keys, vocab, bank, width, parent.tolist(), stats])) != [
        meta[k] for k in ("keys", "vocab", "bank", "width", "parent", "stats")
    ]:
        raise ValueError("Training dictionary changed")
    c = Contracts(meta)
    role_targets, info = c.labels(targets)
    if info["active"] != 2 * stats["stitches"] or (
        not first and info["active"] != 603324
    ):
        raise ValueError("Wrong training population")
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
            state, hist = fit_arm(x, y, meta, offsets, arm, c, role_targets[arm])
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
        {"source": h, "base": BASE[part], "fits": fits, **info},
    )
    print(part, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
