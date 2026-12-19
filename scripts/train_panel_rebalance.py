"""Balance context within structural labels using only the training split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_anchored_links import fit_one
from train_typed_links import (
    ARMS,
    SEED,
    backbone,
    protocol,
    refine,
    train_rows,
)

ARMS_PLUS = (*ARMS, "placebo")
SPEC = Path("docs/panel-context-balance.md")
ORIGINAL = "38e0e406ce83b0d32697c935af435df758d33d3d350c087a23ce65e40b5a8623"


def balance(keys, vocab, y):
    starts = np.cumsum([0] + list(map(len, vocab)))
    data = y.numpy()
    if not ((data >= starts[:-1]) & (data < starts[1:])).all():
        raise ValueError("Wrong option group")
    active = (data != starts[:-1]).astype(np.float64)
    panel = [j for j, k in enumerate(keys) if len(k) == 1]
    n = len(data)
    ab = active.T @ active[:, panel]
    a = active.sum(0)[:, None]
    b = a[panel].T
    ok = np.minimum.reduce([ab, a - ab, b - ab, n - a - b + ab]) >= 8
    phi = np.abs(n * ab - a * b) / np.sqrt(np.maximum(a * b * (n - a) * (n - b), 1.0))
    phi[~ok] = 0
    weights = np.ones_like(active)
    placebo = weights.copy()
    chosen = []
    effect = 0
    rng = np.random.default_rng(1216)
    for j, k in enumerate(keys):
        for i, h in enumerate(panel):
            if keys[h][0] in k:
                phi[j, i] = 0
        i = int(phi[j].argmax())
        if phi[j, i] < 0.15:
            chosen.append(-1)
            continue
        h = panel[i]
        chosen.append(h)
        for label in range(starts[j], starts[j + 1]):
            idx = np.flatnonzero(data[:, j] == label)
            ctx = active[idx, h].astype(np.int64)
            sizes = np.bincount(ctx, minlength=2)
            if sizes.min() < 8 or sizes[0] == sizes[1]:
                continue
            raw = np.minimum(4.0, len(idx) / (2 * sizes[ctx]))
            w = raw / raw.mean()
            weights[idx, j] = w
            placebo[idx, j] = rng.permutation(w)
            effect += 1
    expected = np.bincount(data.ravel())
    for arr in (weights, placebo):
        if not np.allclose(
            np.bincount(data.ravel(), weights=arr.ravel()), expected, atol=1e-7, rtol=0
        ):
            raise ValueError("Label mass changed")
    at = weights != 1
    stats = {
        "chosen": chosen,
        "contexts": sum(h >= 0 for h in chosen),
        "groups": len(keys),
        "reweighted_options": effect,
        "changed": int(at.sum()),
        "total": int(at.size),
        "changed_present": int((at & active.astype(bool)).sum()),
        "permuted": int((weights != placebo).sum()),
        "min": float(weights.min()),
        "max": float(weights.max()),
        "hashes": [hashlib.sha256(w.tobytes()).hexdigest() for w in (weights, placebo)],
    }
    return torch.from_numpy(weights).float(), torch.from_numpy(placebo).float(), stats


def run(features, data, serial, plain, paired, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    private(root)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    part = "first" if first else "all"
    src = root / "typed_fit"
    out = root / "panel_rebalance_fit"
    out.mkdir(exist_ok=True)
    srcmeta = protocol(data, plain, cfg)
    m = read(src / part / "done.json")
    if not (
        digest(src / "all/done.json") == ORIGINAL
        and srcmeta == read(src / "protocol.json")
        and digest(src / "protocol.json") == m["source"]
        and m["n"] == (128 if first else 10000)
        and (first or m["orders"] == cfg["orders"])
        and digest(data / "program.npy")
        == read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Original inputs missing")
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": {
            **srcmeta["helpers"],
            **signature(
                (
                    "train_typed_links",
                    "train_anchored_links",
                    "train_aligned_quotas",
                    "decode_boundary_bundles",
                    "propose_bundle_graphs",
                )
            ),
        },
        "plan": digest(SPEC),
        "seed": SEED,
        "original": [digest(src / s / "done.json") for s in ("first", "all")],
        "paired": cfg["paired"],
    }
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Different pilot")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, m["n"])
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
        m[k] for k in ("keys", "vocab", "bank", "width", "parent", "stats")
    ]:
        raise ValueError("Changed label space")
    w, placebo, counts = balance(keys, vocab, y)
    print({k: v for k, v in counts.items() if k != "chosen"}, flush=True)
    path = out / part
    path.mkdir(exist_ok=True)
    if first:
        for arm in ARMS:
            state, hist = fit_one(
                x, targets[arm], offsets, m, SEED, arm, torch.ones_like(w)
            )
            p = src / part / (arm + ".pt")
            expected = torch.load(p, map_location="cpu", weights_only=True)
            if (
                digest(p) != m["fits"][arm]["hash"]
                or hist != m["fits"][arm]["loss"]
                or not all(torch.equal(state[k], expected[k]) for k in expected)
            ):
                raise ValueError("Failed uniform pilot")
    fits = {}
    for method in ARMS_PLUS:
        arm = "typed" if method == "placebo" else method
        p = path / (method + ".pt")
        token = counts["hashes"][int(method == "placebo")]
        receipt = path / (method + ".json")
        if receipt.exists():
            rec = read(receipt)
            if (
                rec["source"] != h
                or rec["hash"] != digest(p)
                or rec["weights"] != token
                or len(rec["loss"]) != len(m["orders"])
            ):
                raise ValueError("Invalid state")
        else:
            state, hist = fit_one(
                x,
                targets[arm],
                offsets,
                m,
                SEED,
                arm,
                placebo if method == "placebo" else w,
            )
            torch.save(state, p)
            rec = {"source": h, "hash": digest(p), "loss": hist, "weights": token}
            record_json(receipt, rec)
        fits[method] = rec
    record_json(
        path / "done.json", {"source": h, "n": m["n"], "fits": fits, "counts": counts}
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
