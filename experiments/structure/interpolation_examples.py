"""Build a training-only table of multiplier estimates from a disjoint neighbor bank."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import train_signed_feed as signed
from train_receiver import shape_targets

from experiments.structure import conditional_cells as cells

model = cells.parent
base = cells.base
old = cells.old
SPEC = Path("docs/learn-amount-interval.md")
STUDY = "interpolation_examples"


def calibration(index):
    return index % 5 == 0


def features(values, donor, receiver, n):
    if len(values) != 6 or any(not 1.1 <= v <= 3.0 for v in values):
        raise ValueError("Candidate range")
    if not 0 <= n <= 64 or not all(
        math.isfinite(v) and v >= 0 for v in (donor, receiver)
    ):
        raise ValueError("Invalid context")
    return [*values, math.asinh(donor / 120), math.asinh(receiver / 120), n / 64]


def pair(bank, other, key, z, i, r):
    if not calibration(i):
        raise ValueError("Query outside calibration fold")
    n, a = bank.query(key, z, bank.x[i], r)
    m, b = other.query(key, z, other.x[i], r)
    if n != m or a[:4] != b[:4]:
        raise ValueError("Different controls")
    return n, [*a[:4], b[4], a[4]]


def save(out, record):
    f = out / "examples.npy"
    if f.exists():
        if not np.array_equal(np.load(f, allow_pickle=False), record):
            raise ValueError("Conflicting examples")
    else:
        with f.open("xb") as fd:
            np.save(fd, record, allow_pickle=False)
    return old.digest(f)


@torch.no_grad()
def run(
    features_path,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    root,
    original,
    small,
):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = root / STUDY / ("small" if small else "full")
    net, x, cfg = base.backbone(features_path, data, serial, plain, "train")
    selected = signed.load(trained, cfg, plain, relations)["separate"]
    free, short = base.load(prior, cfg, plain, relations, fit)
    blocks, other, _ = cells.paired_inputs(features_path, original, cfg)
    other_stage = old.read(root / cells.STUDY / out.name / "protocol.json")
    parent = old.read(root / model.STUDY / out.name / "protocol.json")
    if (
        short != small
        or blocks != other_stage["blocks"]
        or other_stage["paired"] != cfg["paired"]
        or parent["weights"]
        != [old.digest(p / "done.json") for p in (plain, relations, fit, prior)]
    ):
        raise ValueError("Training sources")
    tag = {
        "code": old.digest(Path(__file__)),
        "plan": old.digest(SPEC),
        "small": small,
        "signed": old.digest(trained / "done.json"),
        "paired": cfg["paired"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (base, signed, model, cells, cells.cells)
        ],
        "helpers": base.helpers(),
        "labels": old.digest(data / "protocol.json"),
        "parents": [
            old.digest(root / k / out.name / "protocol.json")
            for k in (model.STUDY, cells.STUDY)
        ],
    }
    if not small:
        pilot = out.parent / "small"
        done = old.read(pilot / "done.json")
        prev = old.read(pilot / "protocol.json")
        if (
            not prev["small"]
            or done["source"] != old.digest(pilot / "protocol.json")
            or done["file"] != old.digest(pilot / "examples.npy")
            or any(tag[k] != prev[k] for k in tag if k not in ("small", "parents"))
        ):
            raise ValueError("Pilot drift")
        tag["pilot"] = old.digest(pilot / "done.json")
    out.mkdir(parents=True, exist_ok=True)
    old.record_json(out / "protocol.json", tag)
    offsets, rows = model.prepare(
        net, x, model.heads(relations, plain, cfg), data, small
    )
    if len(rows) != (128 if small else 10000):
        raise ValueError("Training size")
    print("Images", len(rows), flush=True)
    targets = shape_targets(rows, data)
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
    bank = []
    queries = []
    all_gathers = 0
    for i, (a, _, idx, k, c, y, truth) in enumerate(targets):
        active = torch.where(y[:, 0] >= 3)[0].tolist()
        if not active:
            continue
        all_gathers += len(active)
        t = seq[offsets[i] : offsets[i + 1]].tolist()
        top = base.topology(base.sizes(t), idx, len(a))
        _, _, _, vec, _, before = free["free"](a, idx, k, c, None, False, top)
        f = model.features(t, vec.numpy(), before.numpy())
        if calibration(i):
            codes = signed.decode(selected(signed.directions(a, idx)))[0]
        for j in active:
            d = int(y[j, 0]) - 3
            key, z = model.describe(f, j, d)
            value = float(y[j, 1])
            if not calibration(i):
                bank.append((key, z, i, value))
            elif codes[j] and codes[j][:2] == ["gather", d]:
                queries.append(
                    (
                        i,
                        j,
                        key,
                        z,
                        codes[j][2],
                        float(before[j, d]),
                        float(before[j, 1 - d]),
                        math.exp(value),
                        float(truth[j, 1 - d]),
                    )
                )
    if (
        all_gathers != (788 if small else 55096)
        or any(calibration(r[2]) for r in bank)
        or not queries
    ):
        raise ValueError("Invalid fold")
    print(
        "Reference, bank and correct predicted gathers",
        all_gathers,
        len(bank),
        len(queries),
        flush=True,
    )
    projected = model.Bank(bank, x.numpy().astype(float))
    low = model.Bank(bank, other.numpy().astype(float))
    examples = []
    for i, j, key, z, r, d, b, v, y in queries:
        n, values = pair(projected, low, key, z, i, r)
        examples.append([i, j, *features(values, d, b, n), v, y])
        if len(examples) % 2000 == 0:
            print("Queries", len(examples), flush=True)
    matrix = np.asarray(examples, dtype=np.float64)
    if not np.isfinite(matrix).all() or matrix.shape != (len(queries), 13):
        raise ValueError("Broken table")
    h = save(out, matrix)
    old.record_json(
        out / "done.json",
        {
            "source": old.digest(out / "protocol.json"),
            "file": h,
            "n": len(matrix),
            "images": len(set(matrix[:, 0])),
            "gathers": all_gathers,
            "bank": len(bank),
        },
    )
    print(out.name, old.digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "root",
        "original",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--small", action="store_true")
    run(**vars(p.parse_args()))
