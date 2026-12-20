"""Estimate readout-only leave-one-out errors using the original frozen features."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode
from fit_edge_budgets import DIM, hidden, protocol, read_fit
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from rank_edge_budgets import BUDGET

from sewable.gen.train import target_of

SPEC = Path("docs/seam-probability.md")


def press(x, y, model, penalty=DIM):
    n, p = x.shape
    if n < 2:
        return np.zeros(y.shape[1])
    u = x - x.mean(0)
    if n <= p:
        inv = np.linalg.inv(u @ u.T + penalty * np.eye(n))
        denom = penalty * np.diag(inv) - 1 / n
    else:
        denom = (
            1
            - 1 / n
            - np.sum(u * np.linalg.solve(u.T @ u + penalty * np.eye(p), u.T).T, axis=1)
        )
    if np.min(denom) <= 0:
        raise ValueError("Invalid leverage")
    e = y - x @ model[:-4] - model[-4]
    return np.mean((e / denom[:, None]) ** 2, axis=0)


def spreads(obs, h, params):
    pool = df = 0
    stats = {}
    for key, rows in sorted(obs.items()):
        ids, vals = zip(*rows, strict=True)
        y = np.stack(vals)
        model = params[key]
        x = h[list(ids)]
        u = x - x.mean(0)
        v = y - y.mean(0)
        if not (
            np.allclose(y.mean(0), model[-3])
            and np.allclose(x.mean(0) @ model[:-4] + model[-4], model[-3])
            and np.allclose(u.T @ (v - u @ model[:-4]), DIM * model[:-4], atol=1e-7)
        ):
            raise ValueError("Original readout changed")
        ss = (v**2).sum(0)
        pool += ss.sum()
        df += (len(y) - 1) * len(ss)
        stats[key] = (len(y) - 1, ss, press(x, y, model))
    result = {}
    for key, (d, ss, err) in stats.items():
        prior = (ss + 8 * pool / df) / (d + 8)
        post = (err * (d + 1) + 8 * prior) / (d + 9) if d else prior
        result[key] = np.sqrt(np.stack([post, prior], axis=1).clip(min=0.03**2))
    return result


def train(features, data, serial, plain, paired, root, first):
    private(root)
    _, keys, vocab, _, cfg, h = hidden(features, data, serial, plain, root, "train")
    srcfit = root / "edge_budget_fit"
    if digest(srcfit / "all/done.json") != BUDGET or read(
        srcfit / "protocol.json"
    ) != protocol(data, paired, cfg):
        raise ValueError("Different source")
    out = root / "seam_spread"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "fit": BUDGET,
            "source": digest(srcfit / "protocol.json"),
            "spec": digest(SPEC),
        },
    )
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

    _, params = read_fit(srcfit, part)
    if not np.array_equal(scale, params["scale"]) or set(params) != {"scale", *obs}:
        raise ValueError("Scale or keys changed")
    weights = spreads(obs, h, params)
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
