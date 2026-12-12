"""Use only training structure labels for image-based selection inside a sealed joint beam."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import contour_key, structure

MODES = (
    "prior",
    "nearest",
    "shifted",
    "centroid",
    "shift_centroid",
    "latent",
    "shift_latent",
)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def choose(ids, by_key, counts, nearest, centroid, latent):
    """Earliest candidate wins ties. A novel-only beam keeps its top candidate."""
    groups = list(dict.fromkeys(k for k in by_key if counts.get(k, 0)))
    if not groups:
        return dict.fromkeys(MODES, ids[0])
    scores = {"prior": counts}
    for mode, ctrl, data in (
        ("nearest", "shifted", nearest),
        ("centroid", "shift_centroid", centroid),
        ("latent", "shift_latent", latent),
    ):
        scores[mode] = {k: data[k][0] for k in groups}
        scores[ctrl] = {k: data[k][1] for k in groups}
    return {m: ids[by_key.index(max(groups, key=scores[m].__getitem__))] for m in MODES}


def index(data, n):
    from itertools import pairwise

    from anonymous_pattern import END, NEXT, plan

    if (
        digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Changed training shapes")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        t = f["steps"][:, 0]
        offsets = f["offsets"]
    if len(offsets) != n + 1:
        raise ValueError("Unpaired training data")
    keys = defaultdict(list)
    for i, (a, b) in enumerate(pairwise(offsets)):
        stream = t[a:b].tolist()
        names, pairs, _ = plan(stream)
        ends = [-1] + [j for j, v in enumerate(stream) if v in (NEXT, END)]
        sizes = dict(zip(names, [y - x - 1 for x, y in pairwise(ends)], strict=True))
        key = contour_key(sizes, [(tuple(u), tuple(v), f) for u, v, f in pairs])
        keys[key].append(i)
    return keys


def select(item, bank, train, query, encoded, z):
    rank = item["rank"]
    if not item["beams"]:
        return {"rank": rank, "picks": dict.fromkeys(MODES, 0), "supported": 0}
    ids = item["beams"]["joint"]
    keys = [
        (
            contour_key(*structure(item["drawings"][j]["geometry"]))
            if item["drawings"][j]["status"] == "ok"
            else None
        )
        for j in ids
    ]
    seen = [k for k in dict.fromkeys(keys) if k in bank]
    counts = {k: len(bank[k]) for k in seen}
    nearest = {k: (train[bank[k]] @ query.T).max(0) for k in seen}
    centroid = {k: query @ unit(train[bank[k]].mean(0)) for k in seen}
    latent = {k: z @ unit(encoded[bank[k]].mean(0)) for k in seen}
    picks = choose(ids, keys, counts, nearest, centroid, latent)
    return {"rank": rank, "picks": picks, "supported": len(seen)}


def run(features, data, serial, plain, pred, draw, out, first):
    import torch
    from train_pair_readout import backbone

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    net, train, cfg = backbone(features, data, serial, plain, "train")
    _, val, meta = backbone(features, data, serial, plain, "val")
    lock = read(draw / "done.json")
    ctrl = read(draw / "protocol.json")
    if (
        meta != cfg
        or lock["source"] != digest(draw / "protocol.json")
        or ctrl["source"] != digest(pred / "sealed.json")
        or ctrl["code"] != digest(Path(__file__).with_name("predict_joint_runs.py"))
        or ctrl["helpers"] != signature(ctrl["helpers"])
        or read(pred / "sealed.json")["fit"] != digest(plain / "done.json")
        or len(lock["files"]) != len(val)
    ):
        raise ValueError("Mismatched beam")
    bank = index(data, len(train))
    with torch.no_grad():
        latent = net.image(train).numpy()
        query = net.image(val).numpy()
    mean = latent.mean(0)
    latent, query = unit(latent - mean), unit(query - mean)
    train, x = unit(train.numpy()), unit(val.numpy())
    rows = []
    for i in range(8 if first else len(val)):
        name = f"case_{i+1:03d}.json"
        item = read(draw / name)
        if (
            item["rank"] != i + 1
            or digest(draw / name) != lock["files"][name]
            or item["source"] != lock["source"]
        ):
            raise ValueError("Changed order")
        rows.append(select(item, bank, train, x[[i, i - 1]], latent, query[[i, i - 1]]))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "train_pair_readout",
                    "stitch_topology",
                    "anonymous_pattern",
                    "train_serial_plain",
                    "mate_image_features",
                )
            ),
            "source": digest(draw / "done.json"),
            "training": cfg,
            "bank": len(bank),
        },
    )
    if not first and read(out / "first.json")["rows"] != rows[:8]:
        raise ValueError("Changed pilot")
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": digest(out / "protocol.json"), "rows": rows},
    )
    print(
        "sealed",
        len(rows),
        len(bank),
        sum(v["supported"] >= 2 for v in rows),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "pred", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
