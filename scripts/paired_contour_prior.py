"""Learn linear relations across doubly sewn rings and draw on sealed image predictions."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from project_panel_chords import motion, operator, revise
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

PLAN = Path("docs/paired-contour-prior.md")
SOURCES = {"swap_draw": "draw_interface_plans", "draw": "draw_conditional_links"}
HASHES = [
    "de2ee05fe8abc2ed7dc8bc8fcd38f9fd581cd5100a82d69782303727fb246f23",
    "0bfd4c055dd0b96767e0ef55c47d1f7da05cc49308e5b438d8636701eb9ae70d",
]
PAIRED = "2b394dcef6fea59872b62f3a9c6fbd92024c651aced4e9a7859a18d65538020f"
ARMS = ("original", "separate", "paired")


def extract(obj):
    panels = obj["panels"]
    names = {p["name"]: j for j, p in enumerate(panels)}
    if len(names) != len(panels) or list(names) != sorted(names):
        raise ValueError("Noncanonical sequence")
    rings = [np.asarray(p["verts"], float) for p in panels]
    if any(
        v.shape != (len(p["edges"]), 2) or len(v) < 3 or not np.isfinite(v).all()
        for p, v in zip(panels, rings, strict=True)
    ):
        raise ValueError("Malformed ring")
    masks = [[0] * len(v) for v in rings]
    links = defaultdict(list)
    for (a, x), (b, y), f in obj["stitches"]:
        i, j = names[a], names[b]
        for q, r in ((i, x), (j, y)):
            if not 0 <= r < len(masks[q]) or masks[q][r] or f not in (0, 1):
                raise ValueError("Bad seam")
            masks[q][r] = 1
        if i < j:
            links[i, j].append((x, y, f))
        if i > j:
            links[j, i].append((y, x, f + 2))
    keys = {
        (i, j): (tuple(masks[i]), tuple(masks[j]), tuple(sorted(v)))
        for (i, j), v in links.items()
        if len(v) >= 2
    }
    return rings, keys


def vector(u, v):
    return np.concatenate((u - u.mean(0), v - v.mean(0))).ravel()


def model(x, split):
    y = np.asarray(x, float)
    m = y.mean(0)
    c = (y - m).T @ (y - m) / len(y)
    return {"mean": m.tolist(), "cov": c.tolist(), "split": split, "n": len(y)}


def filters(parameters):
    m = np.asarray(parameters["mean"], float)
    c = np.asarray(parameters["cov"], float)
    s = parameters["split"]
    eye = np.eye(len(m))
    if (
        not 0 < s < len(m)
        or c.shape != eye.shape
        or not np.allclose(c, c.T)
        or np.linalg.eigvalsh(c)[0] < -1e-6
    ):
        raise ValueError("Invalid covariance")
    separate = c.copy()
    separate[:s, s:] = 0
    separate[s:, :s] = 0
    return {
        k: (m, 100 * np.linalg.solve(b + 109 * eye, eye))
        for k, b in (("paired", c), ("separate", separate))
    }


def fit(paired, n):
    file = paired / "geometry.train.jsonl"
    if (
        digest(paired / "paired.json") != PAIRED
        or digest(file) != read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Training seal changed")
    bank = defaultdict(list)
    count = 0
    for r in islice(records(file), n):
        if r["split"] != "train":
            raise ValueError("Untrusted source")
        rings, keys = extract(json.loads(target_of(r)))
        for (i, j), key in keys.items():
            bank[key].append(vector(rings[i], rings[j]))
        count += 1
    if count != n:
        raise ValueError("Missing samples")
    return [
        {"key": k, **model(bank[k], len(k[0]) * 2)}
        for k in sorted(bank)
        if len(bank[k]) >= 64
    ]


def select(keys, bank):
    pairs = sorted(
        ((-len(k[2]), -bank[k][1], i, j, k) for (i, j), k in keys.items() if k in bank)
    )
    used = set()
    result = []
    for _, _, i, j, k in pairs:
        if i in used or j in used:
            continue
        used.update((i, j))
        result.append((i, j, k))
    return result


def changes(rings, pairs, bank, arm):
    revised = [v.copy() for v in rings]
    for i, j, k in pairs:
        m, weight = bank[k][2][arm]
        dx = (weight @ (m - vector(rings[i], rings[j]))).reshape(-1, 2)
        for r, delta in ((i, dx[: len(rings[i])]), (j, dx[len(rings[i]) :])):
            revised[r] += delta - delta.mean(0)
    return np.concatenate(revised)


def bounded(x, raw, close, prior):
    delta = close(raw) - prior
    factor = max(1, float(np.abs(delta).sum(1).max()) / 10)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite proposal")
    return x + delta / factor


def source(a, d):
    key = a["owners"]["vertical"]
    if key is None:
        raise ValueError("Unexpected baseline rejection")
    item = d["drawings"][d["owners"]["joint"]] if key == "mixed" else a["entries"][key]
    return item["entries"]["separate"]


def propose(item, bank):
    obj = item["drawing"]["geometry"]
    rings, keys = extract(obj)
    pairs = select(keys, bank)
    x = np.concatenate(rings)
    owners = {"original": "original"}
    entries = {}
    seen = {x.tobytes(): "original"}
    stats = {}
    if pairs:
        p = parse_output(compact(obj), "geometry")[0]
        close = operator(obj, item["rules"])
        prior = close(x)
    for k in ARMS[1:]:
        y = x
        if pairs:
            y = bounded(x, changes(rings, pairs, bank, k), close, prior)
        owner = seen.setdefault(y.tobytes(), k)
        owners[k] = owner
        if k == owner:
            entries[k] = revise(obj, y, item["rules"])
            stats[k] = motion(entries[k], p)
            if stats[k]["start_um"] > 10000 or stats[k]["solve_um"] > 10000:
                raise ValueError("Excess movement")
    return {
        "pairs": [[i, j, bank[k][0]] for i, j, k in pairs],
        "owners": owners,
        "entries": entries,
        "motion": stats,
    }


def prepare(root, paired, first):
    folder = root / "ring_fit"
    folder.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": signature(("audit_stitch_novelty", "predict_stitch_program")),
        "train": PAIRED,
        "plan": digest(PLAN),
    }
    record_json(folder / "protocol.json", stamp)
    h = digest(folder / "protocol.json")
    if not first and read(folder / "first.json")["source"] != h:
        raise ValueError("Need training pilot")
    n = 128 if first else 10000
    models = fit(paired, n)
    path = folder / ("first.json" if first else "all.json")
    record_json(path, {"source": h, "n": n, "models": models})
    for v in models:
        filters(v)
    print("fit", n, len(models), sum(v["n"] for v in models), digest(path))


@torch.no_grad()
def run(root, first, paired=None):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if paired is not None:
        return prepare(root, paired, first)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    folder = root / "ring_fit"
    info = read(folder / "protocol.json")
    trained = read(folder / "all.json")
    if not (
        [digest(root / k / "all/done.json") for k in src] == HASHES
        and info["helpers"] == signature(info["helpers"])
        and info["code"] == digest(Path(__file__))
        and info["plan"] == digest(PLAN)
        and trained["source"] == digest(folder / "protocol.json")
        and trained["n"] == 10000
    ):
        raise ValueError("Training or drawing drift")
    bank = {}
    for idx, v in enumerate(trained["models"]):
        a, b, c = v["key"]
        bank[tuple(a), tuple(b), tuple(map(tuple, c))] = (idx, v["n"], filters(v))
    if not bank or len(bank) != len(trained["models"]):
        raise ValueError("Lost keys")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": HASHES,
        "helpers": {
            **src["swap_draw"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "project_panel_chords",
                    "train_panel_vectors",
                    "predict_receiver",
                    "marginal_draw",
                )
            ),
        },
        "plan": info["plan"],
        "fit": digest(folder / "all.json"),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        hashes = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        a, d = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if a["input"]["draw"] != hashes["draw"]:
            raise ValueError("Changed drawing")
        rows.append({"rank": i, "input": hashes, **propose(source(a, d), bank)})
        if i % 100 == 0:
            print("drawn", i, flush=True)
    seal(root / "ring_draw", stamp, rows, first)
    print(
        "affected",
        sum(bool(r["pairs"]) for r in rows),
        "pairs",
        sum(len(r["pairs"]) for r in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--paired", type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
