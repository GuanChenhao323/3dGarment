"""Transfer evidence between translated and role-compatible local sewing choices."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import train_typed_links
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from train_typed_links import (
    SEED,
    Slots,
    backbone,
    batches,
    order_hash,
    protocol,
    refine,
    train_rows,
)

SPEC = Path("docs/recurring-structures.md")
STUDY = "recurring_fit"
BASE = {
    "first": "7d838bc53daa24904c5c672ee9baeef92c996f45ea9b4c7dc83d0d3374bf4da9",
    "all": "38e0e406ce83b0d32697c935af435df758d33d3d350c087a23ce65e40b5a8623",
}
ARMS = ("directed", "structure", "permuted")


def swap(c):
    if not 0 <= c <= 6:
        raise ValueError("Unknown role")
    return 1 + ((c - 1) ^ 1) if c else 0


def signature(key, option, roles):
    if not option:
        raise ValueError("Absence is private")
    if len(key) == 1:
        return ("panel", tuple(option))
    loop = key[0] == key[1]
    left = min(i for i, j, f in option)
    right = min(j for i, j, f in option)
    if loop:
        left = right = min(left, right)
    rows = []
    for (i, j, f), role in zip(option, roles, strict=True):
        if f not in range(4) or loop and i >= j:
            raise ValueError("Invalid edge ordering")
        rows.append((i - left, j - right, f % 2, swap(role) if f >= 2 else role))
    a = tuple(sorted(rows))
    if loop:
        return ("loop", a)
    b = tuple(sorted((j, i, f, swap(c)) for i, j, f, c in rows))
    return ("external", min(a, b))


def membership(meta, arm):
    if arm not in ARMS:
        raise ValueError("Invalid arm")
    rng = np.random.default_rng(SEED + 1)
    groups = []
    labels = []
    cats = {}
    at = 0
    for group, (key, opts, width) in enumerate(
        zip(meta["keys"], meta["vocab"], meta["width"], strict=True)
    ):
        current = []
        for opt in opts:
            for entry in meta["bank"][at] or [None]:
                if meta["parent"][len(labels) + len(current)] != at:
                    raise ValueError("Option drift")
                if not opt:
                    label = ("private", group)
                else:
                    roles = entry[0] if entry and arm != "structure" else [0] * len(opt)
                    label = signature(key, opt, roles)
                current.append(cats.setdefault(label, len(cats)))
            at += 1
        if len(current) != width or opts[0]:
            raise ValueError("Offset mismatch")
        if arm == "permuted":
            current[1:] = rng.permutation(current[1:]).tolist()
        groups.extend([group] * width)
        labels.extend(current)
    if at != len(meta["bank"]) or len(labels) != len(meta["parent"]):
        raise ValueError("Wrong bank")
    return groups, labels


class Share:
    def __init__(self, groups, labels):
        if not labels or len(labels) != len(groups):
            raise ValueError("Size drift")
        pairs = list(zip(groups, labels, strict=True))
        count = Counter(labels)
        local = Counter(pairs)
        cols = {}
        self.index = torch.tensor(labels)
        self.local = torch.tensor([cols.setdefault(p, len(cols)) for p in pairs])
        other = torch.tensor([count[k] - local[g, k] for g, k in pairs])
        self.weight = torch.where(other > 0, 0.5 / other.clamp_min(1), 0.0)
        self.dim = int(self.index.max()) + 1
        self.width = len(cols)
        self.info = {
            "shared": int((other > 0).sum()),
            "largest": int(other.max()),
            "classes": len(count),
        }

    def __call__(self, z):
        if z.ndim != 2 or z.size(1) != len(self.index):
            raise ValueError("Wrong input size")

        def sums(index, n):
            idx = index.expand(len(z), -1)
            return z.new_zeros(len(z), n).scatter_add_(1, idx, z).gather(1, idx)

        return z + self.weight * (
            sums(self.index, self.dim) - sums(self.local, self.width)
        )


def original(root, part):
    folder = root / "typed_fit" / part
    if digest(folder / "done.json") != BASE[part]:
        raise ValueError("Unknown fit")
    return read(folder / "done.json")


def stamp(data, plain, cfg):
    return {
        "code": digest(Path(__file__)),
        "protocol": protocol(data, plain, cfg),
        "spec": digest(SPEC),
        "original": BASE,
        "torch": str(torch.__version__),
        "trainer": digest(Path(train_typed_links.__file__)),
    }


def fit_arm(x, t, meta, offsets, arm):
    torch.manual_seed(SEED)
    net = Slots(x.size(1), [range(j) for j in meta["width"]])
    share = None if arm == "typed" else Share(*membership(meta, arm))
    if share:
        net.net.register_forward_hook(lambda module, args, z: share(z))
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
            loss = net.loss(x[idx], t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        scheduler.step()
        history.append(total / meta["n"])
        print(arm, epoch + 1, round(history[-1], 6), flush=True)
    return net.state_dict(), history, share.info if share else {}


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
        if p["source"] != h or not p["replay"] or len(p["fits"]) != 3:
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
    if first:
        state, hist, _ = fit_arm(x, targets["typed"], meta, offsets, "typed")
        f = root / "typed_fit/first/typed.pt"
        old = torch.load(f, map_location="cpu", weights_only=True)
        if (
            digest(f) != meta["fits"]["typed"]["hash"]
            or hist != meta["fits"]["typed"]["loss"]
            or any(not torch.equal(v, old[k]) for k, v in state.items())
        ):
            raise ValueError("Pilot replay failed")
        print("unmodified weights and losses identical", flush=True)
    fits = {}
    for arm in ARMS:
        f = path / (arm + ".pt")
        receipt = path / (arm + ".json")
        if receipt.exists():
            rec = read(receipt)
            if rec["source"] != h or digest(f) != rec["weights"]:
                raise ValueError("Stale fit")
        else:
            state, hist, info = fit_arm(x, targets["typed"], meta, offsets, arm)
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
        {"source": h, "base": BASE[part], "fits": fits, "replay": first},
    )
    print(part, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
