"""Collect per-design training intervals for each ordered variable gather."""

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import encode, records, target_of, train_rows
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from seam_fragments import signature
from train_typed_links import label_row

from experiments.structure import gather_vote as vote
from experiments.structure import predict_branch_supervision as pred

reg = pred.train.reg
STUDY = "ordered_gather_fit"
SPEC = Path("docs/local-gather-vote.md")


def state(path, meta):
    out = {}
    for k in ("mean", "std"):
        f = path / (k + ".npy")
        if digest(f) != meta["state"][k]:
            raise ValueError("Changed normalization")
        out[k] = np.load(f, allow_pickle=False)
    return out


def stamp(features, data, paired, root, tower, cells, cfg):
    info = pred.train.stamp(root, features, tower, cells, cfg)
    src = root / pred.train.STUDY
    if (
        read(src / "protocol.json") != info
        or digest(src / "all/done.json")
        != read(root / pred.STUDY / "protocol.json")["fit"]
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Source drift")
    return {
        "paired": cfg["paired"],
        "code": digest(Path(__file__)),
        "calc": digest(Path(vote.__file__)),
        "spec": digest(SPEC),
        "source": digest(src / "all/done.json"),
        "data": digest(data / "protocol.json"),
        "train": digest(src / "protocol.json"),
        "helpers": signature(
            (
                "train_typed_links",
                "boundary_bundles",
                "probe_mate_length",
                "train_regional_programs",
                "mate_image_features",
            )
        ),
    }


def collect(data, paired, cfg, n, m, bands):
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    if reg.compact([keys, vocab]) != reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Different vocabulary")
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Different operations")
    labels = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
    index = {k: j for j, k in enumerate(keys)}
    lookup = {
        (h, tuple(t)): (j, median, count)
        for h, options in enumerate(m["bank"])
        for j, (t, median, count) in enumerate(options)
    }
    logs = defaultdict(list)
    groups = {}
    total = checked = reversed_count = 0
    seq = itertools.islice(records(paired / "geometry.train.jsonl"), n)
    for i, ((a, b), item) in enumerate(
        zip(itertools.pairwise(offsets), seq, strict=True)
    ):
        obj = json.loads(target_of(item))
        masks = encode(obj)
        original = {
            (min(tuple(u), tuple(v)), max(tuple(u), tuple(v))): (tuple(u), tuple(v))
            for u, v, _ in obj["stitches"]
        }
        panels = {p["name"]: p for p in obj["panels"]}
        choices = [masks.get(k, ()) for k in keys]
        for k, t, values in label_row(keys, choices, tokens[a:b], labels[a:b]):
            g = index[k]
            h = int(y[i, g])
            j, _, _ = lookup[h, t]
            logs[h, t].append(values)
            total += len(t)
            ordered = [[], []]
            for pos, code in enumerate(t):
                if code not in (5, 6):
                    continue
                x, z, flag = masks[k][pos]
                addresses = ((k[0], x), (k[1], z))
                role = vote.donor(code, flag)
                raw = original[addresses]
                if (
                    raw[code - 5] != addresses[role]
                    or raw[6 - code] != addresses[1 - role]
                ):
                    raise ValueError("Original donor or receiver changed")
                checked += 1
                reversed_count += int(bool(flag // 2))
                ordered[role].append(pos)
            for typ, slot in enumerate(ordered):
                if not slot:
                    continue
                side = 1 - typ
                ratios = [math.exp(values[s]) for s in slot]
                lengths = [
                    curve(panels[k[side]], masks[k][s][side]).length() for s in slot
                ]
                lo, hi = vote.bounds(ratios, lengths)
                block = groups.setdefault(
                    f"{h}_{j}_{typ}",
                    {"band": bands[g], "ids": [], "intervals": [], "logs": []},
                )
                block["ids"].append(i)
                block["intervals"].append([lo, hi])
                block["logs"].extend(values[s] for s in slot)
    if logs.keys() != lookup.keys() or (n == 10000 and total != 301662):
        raise ValueError("Missing labels")
    for key, rows in logs.items():
        _, median, count = lookup[key]
        if len(rows) != count or not np.array_equal(np.median(rows, axis=0), median):
            raise ValueError("Training median mismatch")
    for block in groups.values():
        block["center"] = float(np.median(block.pop("logs")))
    return groups, total, checked, reversed_count


def check(folder, part):
    f = folder / part
    meta = read(f / "done.json")
    if (
        meta["source"] != digest(folder / "protocol.json")
        or meta["n"] != (128 if part == "first" else 10000)
        or any(digest(f / k) != v for k, v in meta["files"].items())
    ):
        raise ValueError("Training receipt")
    return meta


def run(features, data, serial, plain, paired, root, tower, cells, first):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    folder = root / STUDY
    folder.mkdir(exist_ok=True)
    tag = stamp(features, data, paired, root, tower, cells, cfg)
    record_json(folder / "protocol.json", tag)
    part = "first" if first else "all"
    if not first:
        check(folder, "first")
    path = folder / part
    path.mkdir(exist_ok=True)
    if (path / "done.json").exists():
        print(check(folder, part))
        return
    baseline = root / "regional_fit" / part
    m = read(baseline / "done.json")
    routed = read(root / pred.train.STUDY / part / "done.json")
    n = 128 if first else 10000
    if routed["n"] != n or routed["source"] != tag["train"]:
        raise ValueError("Wrong map")
    groups, total, checked, reversed_count = collect(
        data, paired, cfg, n, m, routed["bands"]
    )
    x, s = reg.visual(features, tower, cells, "train", n)
    if (
        any(not np.array_equal(s[k], v) for k, v in state(baseline, m).items())
        or reg.D != 1440
    ):
        raise ValueError("Image drift")
    grid = x[:, -reg.D :].numpy().copy()
    record_json(path / "votes.json", groups)
    f = path / "grid.npy"
    if not f.exists():
        tmp = f.with_suffix(".pending")
        try:
            with tmp.open("xb") as stream:
                np.save(stream, grid, allow_pickle=False)
            tmp.replace(f)
        finally:
            tmp.unlink(missing_ok=True)
    if not np.array_equal(grid, np.load(f, allow_pickle=False)):
        raise ValueError("Different training features")
    meta = {
        "source": digest(folder / "protocol.json"),
        "n": n,
        "stitches": total,
        "verified": checked,
        "reversed": reversed_count,
        "groups": len(groups),
        "votes": sum(len(z["ids"]) for z in groups.values()),
        "empty": sum(a > b for z in groups.values() for a, b in z["intervals"]),
        "files": {k: digest(path / k) for k in ("grid.npy", "votes.json")},
    }
    record_json(path / "done.json", meta)
    print(check(folder, part), digest(path / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in pred.train.height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
