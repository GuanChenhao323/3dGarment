"""Test for render information after conditioning on a generated directed seam."""

import argparse
import hashlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import train_panel_vectors as base
from action_lookup import addresses
from anonymous_pattern import name
from predict_pair_readout import heads
from train_reachable_vertex import prepare

from experiments.structure import image_closure as parent

old = parent.old
model = parent.model
SPEC = Path("docs/conditional-image-amount.md")
STUDY = "conditional_image_amount"
ARMS = ("original", "fixed", "lookup", "geometry", "image", "rotated")


def features(tokens, vec, size):
    counts = base.sizes(tokens)
    vec = np.asarray(vec, dtype=np.float64)
    size = np.asarray(size, dtype=np.float64)
    if (
        vec.shape != (sum(counts), 2)
        or not np.isfinite(vec).all()
        or not np.isfinite(size).all()
        or (size < 0).any()
    ):
        raise ValueError("Invalid proposal")
    _, stitches, slots = addresses(tokens)
    if size.shape != (len(stitches), 2):
        raise ValueError("Unaligned pairs")
    panels = {}
    offset = 0
    for i, n in enumerate(counts):
        d = vec[offset : offset + n]
        lengths = np.linalg.norm(d, axis=1)
        panels[name(i)] = np.column_stack(
            [d, np.roll(lengths, 1), np.roll(lengths, -1), np.full(n, lengths.sum())]
        )
        offset += n
    values = []
    for (a, b, _), lengths in zip(stitches, size, strict=True):
        values.append(
            [[l, *panels[p][j]] for l, (p, j) in zip(lengths, (a, b), strict=True)]
        )
    return (
        stitches,
        slots,
        np.arcsinh(np.asarray(values) / 120),
        [math.log(len(counts)), math.log(len(vec))],
    )


def describe(f, j, donor):
    _, slots, values, counts = f
    _, side, context = slots[j]
    return (context, side ^ donor), np.r_[
        values[j, donor], values[j, 1 - donor], counts
    ]


def estimate(g, x, y, q, img):
    # Reuse one residual operator for both labels and all 1440 visual dimensions.
    if len(g) != len(x) or y.shape != (len(g),) or len(g) < 8:
        raise ValueError("Neighborhood")
    centered = g - g.mean(0)
    w = np.linalg.solve(centered.T @ centered + np.eye(g.shape[1]), centered.T)
    eval_w = (q - g.mean(0)) @ w
    y0 = y - y.mean()
    raw = y.mean() + eval_w @ y0
    residual = y0 - centered @ (w @ y0)
    xc = x - x.mean(0)
    features = (xc - centered @ (w @ xc)) / math.sqrt(x.shape[1])
    query = (img - x.mean(0) - eval_w @ xc) / math.sqrt(x.shape[1])
    gram = features @ features.T + np.eye(len(g))
    kernel = features @ query
    weights = np.linalg.solve(gram, kernel)
    # The row permutation applies to features only, so the dual weights permute too.
    return np.array(
        [raw, raw + weights @ residual, raw + np.roll(weights, len(g) // 2) @ residual]
    )


def nearest(g, ids, q):
    order = np.argsort(((g - q) ** 2).sum(1), kind="stable")
    found = set()
    picks = []
    for j in order:
        if ids[j] not in found:
            picks.append(j)
            found.add(ids[j])
            if len(picks) == 64:
                break
    return np.asarray(picks, dtype=int)


def clip(v):
    if not np.isfinite(v):
        raise ValueError("Nonfinite log ratio")
    return min(3.0, max(1.1, math.exp(np.clip(v, 0.0, math.log(3.0)))))


class Bank:
    def __init__(self, examples, x):
        self.x = x
        self.groups = {}
        g = np.stack([v[1] for v in examples])
        self.sd = np.maximum(g.std(axis=0), 0.01)
        by = defaultdict(list)
        for key, row, i, y in examples:
            by[key].append((row / self.sd, i, y))
        for key, seq in by.items():
            z, ids, target = map(np.asarray, zip(*seq, strict=True))
            self.groups[key] = (z, ids, target, clip(np.median(target)))

    def query(self, key, geom, img, r):
        if key not in self.groups:
            return 0, [r, 1.1, r, r, r, r]
        g, ids, y, lookup = self.groups[key]
        q = geom / self.sd
        ix = nearest(g, ids, q)
        pred = (
            [r] * 3
            if len(ix) < 8
            else [clip(t) for t in estimate(g[ix], self.x[ids[ix]], y[ix], q, img)]
        )
        return len(ix), [r, 1.1, lookup, *pred]


def fit_bank(net, x, cfg, data, relations, plain, free, small):
    heads0 = heads(relations, plain, cfg)
    offsets, rows = prepare(net, x, heads0, data, small)
    if len(rows) != (128 if small else 10000):
        raise ValueError("Wrong training set")
    with np.load(data / "shapes.npz", allow_pickle=False) as shapes:
        seq = shapes["steps"][:, 0]
    print("Training images", len(rows), flush=True)
    bank = []
    for i, (a, _, idx, k, c, labels) in enumerate(rows):
        tokens = seq[offsets[i] : offsets[i + 1]].tolist()
        targets = labels[:, 1]
        active = torch.where(targets[:, 0] >= 3)[0].tolist()
        if not active:
            continue
        top = base.topology(base.sizes(tokens), idx, len(a))
        _, _, _, vec, _, before = free(a, idx, k, c, None, False, top)
        f = features(tokens, vec.numpy(), before.numpy())
        for j in active:
            side = int(targets[j, 0]) - 3
            if side not in (0, 1):
                raise ValueError("Bad training role")
            key, z = describe(f, j, side)
            bank.append((key, z, i, float(targets[j, 1])))
    if len(bank) != (788 if small else 55096):
        raise ValueError("Training gather count")
    print("Training gathers", len(bank), flush=True)
    return Bank(bank, x.numpy().astype(float))


def predict(bank, img, plans, raw):
    t = plans["plans"]["joint"]["actions"]
    item = raw["drawings"][raw["owners"]["joint"]]
    draft = item["free"]
    rules = item["entries"]["separate"]["rules"]
    f = features(t, draft["vectors"], draft["before"])
    if model.compact(f[0]) != model.compact(
        draft["drawing"]["geometry"]["stitches"]
    ) or len(f[0]) != len(rules):
        raise ValueError("Changed directed addresses")
    predictions = []
    for j, code in enumerate(rules):
        if code == 0:
            continue
        op, side, r = code
        if op != "gather" or side not in (0, 1):
            raise ValueError("Changed operation")
        n, values = bank.query(*describe(f, j, side), img, r)
        predictions.append(
            {
                "stitch": j,
                "side": side,
                "n": n,
                "values": dict(zip(ARMS, values, strict=True)),
            }
        )
    return predictions


@torch.no_grad()
def run(
    features, data, serial, plain, relations, fit, prior, root, paired, small, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old.private(root)
    out = root / STUDY / ("small" if small else "full")
    net, x, cfg = base.backbone(features, data, serial, plain, "train")
    _, val, other = base.backbone(features, data, serial, plain, "val")
    free, short = base.load(prior, cfg, plain, relations, fit)
    if (
        short != small
        or cfg != other
        or tuple(val.shape) != (500, 1440)
        or tuple(x.shape) != (10000, 1440)
        or cfg["paired"] != old.digest(paired / "paired.json")
        or old.read(root / "plans/protocol.json")["paired"] != cfg["paired"]
    ):
        raise ValueError("Cohort")
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "paired": cfg["paired"],
        "small": small,
        "archives": parent.ARCHIVES,
        "weights": [
            old.digest(p / "done.json") for p in (plain, relations, fit, prior)
        ],
        "vectors": old.digest(Path(base.__file__)),
        "helpers": base.helpers(),
        "addresses": model.signature(
            (
                "action_lookup",
                "anonymous_pattern",
                "panel_interfaces",
                "train_reachable_vertex",
                "train_pair_readout",
                "mate_image_features",
            )
        ),
        "images": [hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in (x, val)],
        "arms": list(ARMS),
    }
    if not small:
        pilot = out.parent / "small"
        old.base.check(pilot, "first")
        prev = old.read(pilot / "protocol.json")
        if (
            any(prev[k] != v for k, v in stamp.items() if k not in ("small", "weights"))
            or not prev["small"]
        ):
            raise ValueError("Pilot mismatch")
        stamp["pilot"] = old.digest(pilot / "first/done.json")
    if not published:
        out.mkdir(parents=True, exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed run")
    arc = [(root / k, old.bind(root / k, h)) for k, h in parent.ARCHIVES.items()]
    bank = fit_bank(net, x, cfg, data, relations, plain, free["free"], small)
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            plans, raw = [old.checked(p, idx, i) for p, idx in arc]
            if raw["input"] != sig[0]:
                raise ValueError("Wrong plan")
            pred = predict(bank, val[i - 1].numpy().astype(float), plans, raw)
            rows.append({"rank": i, "input": sig, "pred": pred})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published)
        if small:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "root",
        "paired",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--small", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
