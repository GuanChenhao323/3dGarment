"""Fit log cut lengths to frozen image features by panel name and occupancy mask."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode, load
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from propose_bundle_graphs import FIT
from seam_fragments import signature
from train_pair_readout import backbone

from sewable.gen.train import target_of

SPEC = Path("docs/length-before-links.md")
DIM = 192


def ridge(x, y, penalty=DIM):
    if x.ndim != 2 or y.ndim != 2 or len(y) != len(x) or not len(y) or penalty <= 0:
        raise ValueError("Invalid ridge inputs")
    a, b = x.mean(0), y.mean(0)
    u, v = x - a, y - b
    n, p = x.shape
    if n <= p:
        beta = u.T @ np.linalg.solve(u @ u.T + penalty * np.eye(n), v)
    else:
        beta = np.linalg.solve(u.T @ u + penalty * np.eye(p), u.T @ v)
    if not np.allclose(u.T @ (v - u @ beta), penalty * beta, atol=1e-7):
        raise ValueError("Ridge optimality error")
    return np.vstack([beta, b - a @ beta, b, y.min(0), y.max(0)])


def estimate(model, x):
    if len(x) + 4 != len(model):
        raise ValueError("Wrong input dimension")
    y = x @ model[:-4] + model[-4]
    return np.exp(np.clip(y, model[-2], model[-1])), np.exp(model[-3])


def hidden(features, data, serial, plain, root, split):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = root.parent / "fit"
    _, x, cfg = backbone(features, data, serial, plain, split)
    if (
        len(x) != (10000 if split == "train" else 500)
        or digest(fit / "all/done.json") != FIT
    ):
        raise ValueError("Unexpected study")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    with torch.no_grad():
        h = net.net[:-1](x).numpy().astype(float)
    if h.shape != (len(x), DIM) or not np.isfinite(h).all():
        raise ValueError("Invalid hidden features")
    return net, keys, vocab, x, cfg, h


def protocol(data, paired, cfg):
    if digest(paired / "paired.json") != cfg["paired"]:
        raise ValueError("Different training assignment")
    meta = read(data / "protocol.json")
    if digest(data / "shapes.npz") != meta["files"]["shapes.npz"]:
        raise ValueError("Wrong action archive")
    return {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "fit": FIT,
        "paired": cfg["paired"],
        "actions": meta["files"]["shapes.npz"],
        "helpers": signature(
            (
                "train_pair_readout",
                "boundary_bundles",
                "train_aligned_quotas",
                "audit_stitch_novelty",
                "probe_mate_length",
                "anonymous_pattern",
                "propose_bundle_graphs",
                "plan_conditional_links",
            )
        ),
    }


def read_fit(out, part):
    folder = out / part
    proof = read(folder / "done.json")
    if (
        proof["source"] != digest(out / "protocol.json")
        or proof["file"] != digest(folder / "weights.npz")
        or proof["n"] != (128 if part == "first" else 10000)
    ):
        raise ValueError("Invalid length fit")
    with np.load(folder / "weights.npz", allow_pickle=False) as f:
        weights = {k: f[k] for k in f.files}
    return proof, weights


def train(features, data, serial, plain, paired, root, first):
    private(root)
    _, keys, vocab, _, cfg, h = hidden(features, data, serial, plain, root, "train")
    out = root / "edge_budget_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", protocol(data, paired, cfg))
    if not first:
        read_fit(out, "first")
    n = 128 if first else 10000
    part = "first" if first else "all"
    folder = out / part
    folder.mkdir(exist_ok=True)
    h = h[:n]
    scale = h.std(0).clip(min=0.0001)
    h = h / scale
    index = {
        (k[0], tuple(v)): f"g{i}_{j}"
        for i, k in enumerate(keys)
        if len(k) == 1
        for j, v in enumerate(vocab[i])
        if v and any(v)
    }
    src = paired / "geometry.train.jsonl"
    if digest(src) != read(paired / "paired.json")["train"]["geometry"]["sha256"]:
        raise ValueError("Different training patterns")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        steps = z["steps"][:, 0]
        offsets = z["offsets"]
    obs = defaultdict(list)
    floors = 0
    total = 0
    count = 0
    for i, r in enumerate(islice(records(src), n)):
        obj = json.loads(target_of(r))
        masks = encode(obj)
        if (
            r["split"] != "train"
            or compile_actions(masks) != steps[offsets[i] : offsets[i + 1]].tolist()
        ):
            raise ValueError("Training order mismatch")
        count += 1
        for panel in obj["panels"]:
            name = panel["name"]
            mask = masks[name,]
            if not any(mask):
                continue
            y = np.array([curve(panel, j).length() for j, t in enumerate(mask) if t])
            if not np.isfinite(y).all() or y.min() < 0:
                raise ValueError("Invalid edge")
            floors += int((y < 0.1).sum())
            total += len(y)
            obs[index[name, mask]].append((i, np.log(y.clip(min=0.1))))
    if count != n or (not first and (len(obs) != len(index) or total != 603324)):
        raise ValueError("Incomplete lengths")
    weights = {"scale": scale}
    for k, rows in sorted(obs.items()):
        ids, y = zip(*rows, strict=True)
        weights[k] = ridge(h[list(ids)], np.stack(y))
    file = folder / "weights.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as z:
            if set(z.files) != set(weights) or any(
                not np.array_equal(z[k], v) for k, v in weights.items()
            ):
                raise ValueError("Conflicting weights")
    else:
        with file.open("xb") as f:
            np.savez_compressed(f, **weights)
    stats = {
        "n": n,
        "edges": total,
        "masks": len(obs),
        "singletons": sum(len(v) == 1 for v in obs.values()),
        "floors": floors,
    }
    record_json(
        folder / "done.json",
        {"source": digest(out / "protocol.json"), "file": digest(file), **stats},
    )
    read_fit(out, part)
    print(stats, digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
