"""Train compatible regional swaps with intact-donor and rotated-axis controls."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import (
    SEED,
    Slots,
    backbone,
    batches,
    compile_actions,
    order_hash,
    train_rows,
)
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_frozen_vision import checksum
from seam_fragments import signature
from train_quadrant_plans import regions, transform

FIT = "b23cd1ca29b46d1bb773f4aaeedb4a42a654271ebb5ca51a14ecafafe7bd6e1b"
PLAN = Path("docs/interface-swaps.md")
ARMS = ("replay", "vertical", "horizontal")


def side(name):
    if name.startswith(("left_", "right_", "sl_")):
        return 0
    if name.startswith(("pant_", "ins_skirt_", "skirt_", "wb_")):
        return 1
    raise ValueError("Unknown panel family")


def groups(keys, base, y):
    role = np.array([side(k[0]) if side(k[0]) == side(k[-1]) else 2 for k in keys])
    panels = np.array([len(k) == 1 for k in keys])
    active = y != base
    both = np.logical_and.reduce(
        [active[:, panels & (role == s)].any(1) for s in (0, 1)]
    )
    parts = defaultdict(list)
    for i in np.flatnonzero(both):
        parts[y[i, role == 2].tobytes()].append(int(i))
    return role == 1, list(parts.values())


def rotation(n, parts, epoch):
    rng = np.random.default_rng(121200 + epoch)
    donor = np.arange(n)
    for ids in parts:
        order = rng.permutation(ids)
        donor[order] = np.roll(order, -1)
    if not np.array_equal(np.sort(donor), np.arange(n)):
        raise ValueError("Donors must form a permutation")
    return donor


def actions(keys, vocab, base, row):
    ix = row - base
    if (ix < 0).any() or (ix >= np.array(list(map(len, vocab)))).any():
        raise ValueError("Invalid slot")
    return compile_actions({keys[i]: vocab[i][ix[i]] for i in np.flatnonzero(ix)})


def design(keys, vocab, y, epochs, folder):
    base = np.cumsum([0] + list(map(len, vocab)))[:-1]
    if sum(map(len, vocab)) > 32767:
        raise ValueError("Slot identifier overflow")
    lower, parts = groups(keys, base, y)
    donors = np.stack([rotation(len(y), parts, e) for e in range(epochs)])
    seen = {}
    for d in [None, *donors]:
        t = y if d is None else np.where(lower, y[d], y)
        for r in t.astype(np.int16):
            seen.setdefault(r.tobytes(), None)
        if t is y:
            train = len(seen)
    labels = np.frombuffer(b"".join(seen), np.int16).reshape(len(seen), -1)
    for r in labels:
        actions(keys, vocab, base, r)
    np.savez_compressed(
        folder / "support.npz", labels=labels, donors=donors, lower=lower
    )
    info = {
        "train": train,
        "total": len(labels),
        "both": sum(map(len, parts)),
        "interfaces": len(parts),
        "swapped": int((donors[0] != np.arange(len(y))).sum()),
        "archive": digest(folder / "support.npz"),
    }
    print(info, flush=True)
    return torch.from_numpy(donors), torch.from_numpy(lower), info


def combine(k, x, y, d, lower):
    if k == "replay":
        return x[d], y[d]
    mask = {"vertical": [0, 0, 1, 1], "horizontal": [0, 1, 0, 1]}[k]
    chosen = torch.tensor(mask, dtype=torch.bool).repeat_interleave(x.shape[1] // 4)
    return torch.where(chosen, x[d], x), torch.where(lower, y[d], y)


def fit(k, x, y, vocab, offsets, orders, folder, donors, lower):
    torch.manual_seed(SEED)
    net = Slots(x.shape[1], vocab)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for e, h in enumerate(orders):
        blocks = batches(offsets, e)
        if order_hash(blocks) != h:
            raise ValueError("Changed order")
        a, b = combine(k, x, y, donors[e], lower)
        total = 0
        for ids in blocks:
            opt.zero_grad(set_to_none=True)
            loss = net.loss(torch.cat((x[ids], a[ids])), torch.cat((y[ids], b[ids])))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(ids)
        sched.step()
        history.append(total / len(x))
        print(k, e + 1, history[-1], flush=True)
    path = folder / f"{k}.pt"
    torch.save(net.state_dict(), path)
    return {
        "history": history,
        "weights": digest(path),
        "parameters": sum(v.numel() for v in net.parameters()),
    }


def local(root, features, tower, split, first=False):
    folder = root / "quadrant_fit"
    p = read(folder / "protocol.json")
    src = folder / ("first" if first else "all")
    m = read(src / "done.json")
    if not (
        digest(folder / "all/done.json") == FIT
        and m["source"] == digest(folder / "protocol.json")
        and p["features"] == digest(features / "protocol.json")
        and p["tower"] == digest(tower / "done.json")
        and m["basis"] == digest(src / "basis.npz")
        and m["fits"]["local"]["weights"] == digest(src / "local.pt")
    ):
        raise ValueError("Stale regional fit")
    raw = regions(tower, features, split, m["n"] if split == "train" else 500)
    s = torch.load(src / "local.pt", map_location="cpu", weights_only=True)
    with np.load(src / "basis.npz", allow_pickle=False) as state:
        x = ((transform(raw, state, "local") - s["mean"]) / s["std"]).clamp(-5, 5)
    if split == "train" and checksum(x.numpy()) != m["fits"]["local"]["images"]:
        raise ValueError("Changed inputs")
    return x, m, p


def run(features, data, serial, plain, paired, tower, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = backbone(features, data, serial, plain, "train")
    x, m, p = local(root, features, tower, "train", first)
    keys, vocab, y, offsets = train_rows(data, paired, cfg, len(x))
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    if not (
        p["paired"] == cfg["paired"]
        and json.loads(json.dumps([keys, vocab])) == [m["keys"], m["vocab"]]
        and orders == m["orders"]
    ):
        raise ValueError("Changed training labels")
    out = root / "swap_fit"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**p["helpers"], **signature(("train_quadrant_plans",))},
            "fit": FIT,
            "plan": digest(PLAN),
            "paired": cfg["paired"],
            "seed": SEED,
        },
    )
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Missing pilot")
    folder = out / ("first" if first else "all")
    folder.mkdir()
    donors, lower, info = design(keys, vocab, y.numpy(), len(orders), folder)
    fits = {
        k: fit(k, x, y, vocab, offsets, orders, folder, donors, lower) for k in ARMS
    }
    record_json(
        folder / "done.json", {"source": h, "n": len(x), "support": info, "fits": fits}
    )
    print("finished", len(x))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "tower", "root"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
