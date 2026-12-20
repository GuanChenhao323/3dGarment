"""Exchange balanced stitching components and estimate their visual displacements."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from draw_port_components import components, footprint
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from seam_fragments import signature
from train_typed_links import (
    SEED,
    Slots,
    backbone,
    batches,
    order_hash,
    refine,
    train_rows,
)

from experiments.structure import recurring_structures as base

STUDY = "exchanged_fit"
SPEC = Path("docs/exchanged-training.md")
ARMS = ("transport", "static", "permuted")
BASE = base.BASE
original = base.original


def stamp(data, plain, cfg):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "base": digest(Path(base.__file__)),
        "helpers": signature(
            (
                "draw_port_components",
                "decode_boundary_bundles",
                "propose_bundle_graphs",
                "boundary_bundles",
            )
        ),
        "protocol": base.stamp(data, plain, cfg)["protocol"],
        "original": BASE,
        "torch": str(torch.__version__),
    }


def checksum(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def exchange(dec, y, t, parent):
    ports = footprint(dec)
    codes = dec.codes[y]
    bank = set(map(tuple, codes))
    used = np.zeros(len(y), dtype=bool)
    result = y.copy()
    typed = t.copy()
    budget = dec.A[len(dec.keys) : dec.start].toarray()
    lo, hi = dec.lo[len(dec.keys) : dec.start], dec.hi[len(dec.keys) : dec.start]
    zeros = np.zeros(len(dec.groups))
    rng = np.random.default_rng(1216)
    swaps = []
    for _ in range(8):
        remaining = rng.permutation(np.flatnonzero(~used))
        for a, b in remaining.reshape(-1, 2):
            _, pieces = components(y[a], y[b], ports, dec.panels)
            if len(pieces) < 2:
                continue
            for k in rng.permutation(len(pieces)):
                ids = [g for g, _ in pieces[k]]
                if not np.any(codes[a, ids] != codes[b, ids]):
                    continue
                i, j = y[a].copy(), y[b].copy()
                i[ids], j[ids] = y[b, ids], y[a, ids]
                if tuple(dec.codes[i]) in bank or tuple(dec.codes[j]) in bank:
                    continue
                sizes = budget[:, np.stack([i, j])].sum(axis=-1)
                if (sizes < lo[:, None]).any() or (sizes > hi[:, None]).any():
                    continue
                dec.unpack(i, zeros, zeros)
                dec.unpack(j, zeros, zeros)
                result[a], result[b] = i, j
                typed[a, ids], typed[b, ids] = t[b, ids], t[a, ids]
                used[[a, b]] = True
                swaps.append([int(a), int(b), ids])
                break
    if (
        not np.array_equal(parent[typed], result)
        or not np.array_equal(np.bincount(t.ravel()), np.bincount(typed.ravel()))
        or (result != y).any(1).sum() != 2 * len(swaps)
    ):
        raise ValueError("Invalid complementary programs")
    return result, typed, swaps


def indicators(codes, n):
    a = np.zeros((len(codes), n))
    a[np.arange(len(codes))[:, None], codes] = 1
    if np.any(a.sum(1) != codes.shape[1]):
        raise ValueError("Repeated class")
    return a


def ridge(codes, x, n):
    a = indicators(codes, n)
    a -= a.mean(0)
    return np.linalg.solve(a.T @ a + 10.0 * np.eye(n), a.T @ x)


def augmented(dec, y, t, parent, x):
    if len(x) < len(y) or y.shape != t.shape:
        raise ValueError("Training rows are not aligned")
    x = x[: len(y)]
    y = y.numpy()
    t = t.numpy()
    u, v, swaps = exchange(dec, y, t, parent.numpy())
    n = int(dec.codes.max() + 1)
    source, target = dec.codes[y], dec.codes[u]
    w = ridge(source, x.numpy(), n)
    delta = ((indicators(target, n) - indicators(source, n)) @ w).astype(np.float32)
    ids = np.where((u != y).any(1))[0]
    if len(ids) == 0 or not np.isfinite(delta).all():
        raise ValueError("No valid exchange")
    if not all(np.array_equal(delta[a], -delta[b]) for a, b, _ in swaps):
        raise ValueError("Inconsistent displacement")
    edit = torch.from_numpy(delta)
    perm = np.random.default_rng(1217).permutation(x.size(1))
    variants = {"transport": x + edit, "static": x, "permuted": x + edit[:, perm]}
    info = {
        "changed": len(ids),
        "new_graphs": len(set(map(tuple, target[ids]))),
        "mean_groups": float((u[ids] != y[ids]).sum(1).mean()),
        "displacement_rms": float(np.sqrt(np.mean(delta[ids] ** 2))),
        "delta": checksum(delta),
        "targets": checksum(v),
        "map": checksum(w),
    }
    return (
        variants,
        torch.from_numpy(v),
        {
            "info": info,
            "swaps": swaps,
            "catalog": [
                list(map(int, z)) for z in sorted(set(map(tuple, target[ids])))
            ],
        },
    )


def fit_arm(x, t, meta, offsets, arm, variant=None):
    torch.manual_seed(SEED)
    net = Slots(x.size(1), [range(j) for j in meta["width"]])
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
        a, b = variant if variant is not None and epoch % 3 == 1 else (x, t)
        total = 0.0
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            loss = net.loss(a[idx], b[idx])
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
        state, hist = fit_arm(x, targets["typed"], meta, offsets, "typed")
        f = root / "typed_fit/first/typed.pt"
        old = torch.load(f, map_location="cpu", weights_only=True)
        if (
            digest(f) != meta["fits"]["typed"]["hash"]
            or hist != meta["fits"]["typed"]["loss"]
            or any(not torch.equal(v, old[k]) for k, v in state.items())
        ):
            raise ValueError("Pilot replay failed")
        print("unmodified weights and losses identical", flush=True)
    variants, mixed, recipe = augmented(
        Search(keys, vocab), y, targets["typed"], parent, x
    )
    record_json(path / "exchange.json", recipe)
    info = recipe["info"]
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
            state, hist = fit_arm(
                x, targets["typed"], meta, offsets, arm, (variants[arm], mixed)
            )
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
            "replay": first,
            "exchange": digest(path / "exchange.json"),
        },
    )
    print(part, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
