"""Draw anonymous panels from image features and local slots selected by Joint."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import curve_params, draw
from audit_boundary_bundles import restore
from audit_stitch_novelty import records
from boundary_bundles import encode
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

MODES = ("mean", "shift", "ridge")


def panel(p):
    xy = np.asarray(p["verts"], float)
    center = xy.mean(0)
    kinds, params = zip(*(curve_params(edge) for edge in p["edges"]), strict=True)
    rest = np.broadcast_to(np.r_[center, p["place"]], (len(xy), 8))
    return kinds, np.column_stack((xy - center, params, rest))


def modes(kinds, values):
    labels = np.array(kinds)
    modal = []
    out = np.array(values, float)
    for j, c in enumerate(labels.T):
        v = int(np.bincount(c, minlength=4).argmax())
        modal.append(v)
        out[c != v, j, 2:6] = out[c == v, j, 2:6].mean(0)
    return modal, out


def ridge(x, y):
    # Center both arguments to leave the intercept unpenalized.
    loc = x.mean(0)
    avg = y.mean(0)
    a = x - loc
    b = (y - avg).reshape(len(y), -1)
    n, d = a.shape
    if n <= d:
        w = a.T @ np.linalg.solve(a @ a.T + d * np.eye(n), b)
    else:
        w = np.linalg.solve(a.T @ a + d * np.eye(d), a.T @ b)
    return loc, avg, w


def library(file, n):
    bucket = defaultdict(list)
    count = 0
    for i, r in enumerate(islice(records(file), n)):
        if r["split"] != "train":
            raise ValueError("Non-training pattern")
        obj = json.loads(target_of(r))
        masks = encode(obj)
        for p in obj["panels"]:
            key = p["name"], masks[p["name"],]
            bucket[key].append((i, *panel(p)))
        count += 1
    if count != n:
        raise ValueError("Missing training designs")
    return bucket


def predict(bucket, x, val, queries):
    predictions = defaultdict(dict)
    for key, ids in sorted(queries.items()):
        indices, kind, values = zip(*bucket[key], strict=True)
        modal, y = modes(kind, values)
        loc, avg, w = ridge(x[list(indices)], y)
        for i in ids:
            vals = {"mean": avg}
            for mode, j in (("ridge", i), ("shift", 113 + (i - 112) % 388)):
                vals[mode] = avg + ((val[j - 1] - loc) @ w).reshape(avg.shape)
            predictions[i][key] = (modal, vals, len(indices))
    return predictions


def render(i, actions, keys, parts, links):
    kinds = []
    coords = {m: [] for m in MODES}
    support = []
    for key in keys:
        k, y, count = parts[key]
        kinds.extend([*k, -1])
        support.append(count)
        for m in MODES:
            coords[m].extend([*y[m], np.zeros(14)])
    outputs = {}
    for m in MODES:
        g, _ = draw(actions, kinds, np.asarray(coords[m]))
        if g["stitches"] != links:
            raise ValueError("Moved link")
        d = {"rank": i, "geometry": g, "status": "ok"}
        try:
            parse_output(compact(g), "geometry")
        except ERRORS as exc:
            d.update(status="generation_rejected", reason=str(exc))
        outputs[m] = d
    return outputs, support


def run(features, data, serial, plain, paired, root, out, first):
    torch.set_num_threads(1)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, val, other = backbone(features, data, serial, plain, "val")
    dm, df = inputs(root / "draw", "all", "draw_boundary_bundles")
    bm, bf = inputs(root / "blind", "all", "decode_boundary_bundles")
    fit = read(root / "fit/all/done.json")
    file = paired / "geometry.train.jsonl"
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and x.shape == (10000, 1440)
        and val.shape == (500, 1440)
        and cfg == other
        and dm["paired"]
        == bm["paired"]
        == cfg["paired"]
        == digest(paired / "paired.json")
        and dm["decoded"] == digest(root / "blind/protocol.json")
        and bm["fit"] == digest(root / "fit/all/done.json")
        and read(root / "fit/protocol.json")["plain"] == digest(plain / "done.json")
        and digest(file) == read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Mismatched inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "anonymous_pattern",
                    "audit_boundary_bundles",
                    "audit_stitch_novelty",
                    "boundary_bundles",
                    "draw_port_stream",
                    "score_stitch_program",
                    "train_pair_readout",
                )
            ),
            "paired": dm["paired"],
            "plain": digest(plain / "done.json"),
            "draw": digest(root / "draw/all/done.json"),
            "blind": digest(root / "blind/all/done.json"),
            "penalty": x.shape[1],
            "shift": 1,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "draw_slot_contours")[1]
    if first:
        library(file, 128)
    bucket = library(file, 10000)
    jobs = {}
    queries = defaultdict(list)
    for i in range(113, 121 if first else 501):
        k = f"case_{i:03d}.json"
        d = checked(root / "draw", df, i)
        b = checked(root / "blind", bf, i)
        original = d["entries"][d["owners"]["joint"]]["drawing"]
        if d["input"] != bf[k] or original["status"] != "ok":
            raise ValueError("Baseline changed")
        v = b["plans"]["joint"]
        slots, _ = restore(fit, v, False)
        keys = [(a[0], t) for a, t in sorted(slots.items())]
        for key in keys:
            queries[key].append(i)
        jobs[i] = v["actions"], keys, original["geometry"]["stitches"]
    print("local fits", len(queries), flush=True)
    preds = predict(bucket, x.numpy().astype(float), val.numpy().astype(float), queries)
    files = {}
    for i, (actions, keys, links) in jobs.items():
        k = f"case_{i:03d}.json"
        outputs, support = render(i, actions, keys, preds[i], links)
        row = {
            "rank": i,
            "source": stamp,
            "draw": df[k],
            "blind": bf[k],
            "drawings": outputs,
            "support": support,
        }
        if pilot and i <= 120 and row != checked(out, pilot, i):
            raise ValueError("Pilot changed")
        record_json(out / k, row)
        files[k] = digest(out / k)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
