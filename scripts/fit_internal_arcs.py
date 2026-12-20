"""Control image use and loss on a design-level split of the original training set."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from fit_gather_vectors import load as bank
from mate_image_features import parts, validate
from paired_program_peers import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch.nn import functional as F
from train_arc_targets import (
    BANK,
    FEATURES,
    SEED,
    Head,
    actions,
    examples,
    interval_loss,
    setup,
)
from visual_gather_votes import PAIRING

PLAN = Path("docs/arc-internal.md")
ARMS = tuple(f"{k}_{a}" for k in ("mass", "hit") for a in ("full", "mask", "dark"))


def partition(names):
    if len(names) != len(set(names)):
        raise ValueError("Repeated design")
    if len(names) == 128:
        return {
            "fit": list(range(96)),
            "select": list(range(96, 112)),
            "check": list(range(112, 128)),
        }
    if len(names) != 10000:
        raise ValueError("Cohort size")
    order = sorted(
        range(128, len(names)),
        key=lambda j: hashlib.sha256(("arc-1212/" + names[j]).encode()).digest(),
    )
    return {
        "fit": list(range(128)) + order[2000:],
        "select": order[1000:2000],
        "check": order[:1000],
    }


def normalize(raw, fit):
    a = raw[fit]
    z = ((raw - a.mean(0)) / a.std(0).clip(0.01)).clip(-5, 5)
    scale = np.linalg.norm(z, axis=1, keepdims=True)
    if not (scale > 0).all():
        raise ValueError("Empty feature")
    return torch.from_numpy(z / scale).float()


def images(feat, split, first):
    meta = locked(feat / "done.json", FEATURES)
    proto = locked(feat / "protocol.json", meta["source"])
    if proto["paired"] != PAIRING or proto["pilot"] or proto["block"] != 128:
        raise ValueError("Wrong features")
    chunks = []
    n = 128 if first else 10000
    for i, file in parts(feat, "train", n):
        info = locked(file.with_suffix(".json"), meta["files"][file.name])
        if info["stamp"] != meta["source"] or info["features"] != digest(file):
            raise ValueError("Image drift")
        chunks.append(validate(file, min(128, n - i)))
    raw = np.concatenate(chunks).astype(np.float64)
    if len({hashlib.sha256(row.tobytes()).digest() for row in raw}) != n:
        raise ValueError("Duplicate image descriptor")
    return normalize(raw, split["fit"])


def masked(x, idx):
    ids, inverse = idx.unique(return_inverse=True)
    keep = (torch.rand(len(ids), 1, 1) >= 0.25) & (torch.rand(len(ids), 144, 1) >= 0.5)
    return (2 * x[ids].reshape(-1, 144, 10) * keep).reshape(-1, 1440)[inverse]


def indices(ids, subset):
    return torch.from_numpy(np.flatnonzero(np.isin(ids.numpy(), subset)))


def reduce_groups(ids, t, ok):
    designs, inv = torch.unique(ids, sorted=True, return_inverse=True)
    if not len(designs):
        raise ValueError("No groups")
    nonmodal = torch.bincount(inv[(t - 1.1).abs() > 1e-6], minlength=len(designs)) > 0
    n = torch.bincount(inv)
    correct = torch.bincount(inv[ok], minlength=len(designs))
    return designs, n, correct, nonmodal


def summary(ids, y, ok):
    _, n, c, nonmodal = reduce_groups(ids, y[:, 0], ok)
    return {
        "designs": len(n),
        "passed": int((n == c).sum()),
        "groups": int(n.sum()),
        "correct": int(c.sum()),
        "nonmodal": int(nonmodal.sum()),
        "whole": int((n[nonmodal] == c[nonmodal]).sum()),
        "pairs": int(n[nonmodal].sum()),
        "hits": int(c[nonmodal].sum()),
    }


@torch.no_grad()
def assess(net, x, z, ids, y, ix, grid):
    net.eval()
    guess = torch.cat([net(z[b], x[ids[b]])[1].argmax(1) for b in ix.split(512)])
    ok = (grid[guess] - y[ix, 0]).abs() * y[ix, 1] / y[ix, 0] <= 3
    return summary(ids[ix], y[ix], ok)


def select(history):
    return max(
        history,
        key=lambda k: (
            history[k]["select"]["whole"],
            history[k]["select"]["hits"],
            -int(k),
        ),
    )


def train(arm, d, x, z, ids, y, fit, dev, grid, mask, orders):
    torch.manual_seed(SEED)
    net = Head(len(grid))
    loss, info = arm.split("_")
    if info == "dark":
        x = torch.zeros_like(x)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(orders) - 1, eta_min=0.0003
    )
    hist = {}
    for epoch, order in enumerate(orders, 1):
        net.train()
        for local in order.split(256):
            b = fit[local]
            im = masked(x, ids[b]) if info == "mask" else x[ids[b]]
            size, h = net(z[b], im)
            target = mask[local]
            cost = (
                interval_loss(h, target)
                if loss == "mass"
                else 10 * F.binary_cross_entropy_with_logits(h, target.float())
            )
            obj = cost + F.smooth_l1_loss(size, y[b, 2].float(), beta=0.1)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        if epoch < len(orders):
            sched.step()
        if epoch in ((1, 2) if len(orders) == 2 else (1, 4, 8, 16)):
            path = d / f"{arm}_{epoch}.pt"
            with path.open("xb") as f:
                torch.save(net.state_dict(), f)
            hist[str(epoch)] = {
                "fit": assess(net, x, z, ids, y, fit, grid),
                "select": assess(net, x, z, ids, y, dev, grid),
                "hash": digest(path),
            }
    choice = select(hist)
    print(arm, choice, [h["select"]["whole"] for h in hist.values()], flush=True)
    return {"chosen": int(choice), "history": hist}


def protocol():
    return {
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "bank": BANK,
        "features": FEATURES,
        "version": str(torch.__version__),
        "seed": SEED,
        "helpers": signature(
            (
                "mate_image_features",
                "train_arc_targets",
                "train_cycle_shape",
                "train_cycle_messages",
                "fit_gather_vectors",
                "predict_stitch_program",
                "paired_program_peers",
                "visual_gather_votes",
                "plan_conditional_links",
                "probe_mate_length",
            )
        ),
    }


def load(root, first=False):
    d = root / "arc_internal_fit" / ("first" if first else "all")
    m = read(d / "done.json")
    if (
        m["protocol"] != protocol()
        or m["arrays"] != digest(d / "groups.npz")
        or m["roster"] != digest(d / "roster.json")
        or set(m["models"]) != set(ARMS)
    ):
        raise ValueError("Changed training")
    roster = read(d / "roster.json")
    if partition(roster["names"]) != roster["split"]:
        raise ValueError("Membership drift")
    for arm, res in m["models"].items():
        if int(select(res["history"])) != res["chosen"]:
            raise ValueError("Epoch drift")
        for k, h in res["history"].items():
            if digest(d / f"{arm}_{k}.pt") != h["hash"]:
                raise ValueError("Model drift")
    return d, m, roster["split"]


def run(feat, data, root, first):
    setup()
    private(root)
    if digest(root / "vector_fit/all/done.json") != BANK:
        raise ValueError("Wrong training bank")
    if not first:
        load(root, True)
    rows = bank(data, root, first)
    names = [k for k, _ in rows]
    split = partition(names)
    x = images(feat, split, first)
    ids, z, y = examples(data, rows)
    fit = indices(ids, split["fit"])
    dev = indices(ids, split["select"])
    grid, mask, _ = actions(y[fit])
    rng = np.random.default_rng(SEED)
    orders = [
        torch.from_numpy(rng.permutation(len(fit))) for _ in range(2 if first else 16)
    ]
    d = root / "arc_internal_fit" / ("first" if first else "all")
    d.mkdir(parents=True, exist_ok=True)
    record_json(d / "roster.json", {"names": names, "split": split})
    with (d / "groups.npz").open("xb") as f:
        np.savez_compressed(f, ids=ids.numpy(), z=z.numpy(), y=y.numpy())
    m = {
        "protocol": protocol(),
        "arrays": digest(d / "groups.npz"),
        "roster": digest(d / "roster.json"),
        "grid": grid.tolist(),
        "models": {},
    }
    print("training", len(fit), len(dev), len(grid), flush=True)
    for arm in ARMS:
        m["models"][arm] = train(arm, d, x, z, ids, y, fit, dev, grid, mask, orders)
    record_json(d / "done.json", m)
    load(root, first)
    print(digest(d / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "data", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
