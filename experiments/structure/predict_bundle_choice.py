"""Score complete typed bundles under the image posterior and training receiver lengths."""

import argparse
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import vocabulary
from boundary_bundles import train_rows
from dictionary_support import Samples
from grade_compact_commands import LOCK
from predict_stitch_program import digest, read, record_json
from read_bundle_roles import emit
from seam_fragments import signature
from train_amount_selector import collect
from train_panel_rebalance import ORIGINAL

from experiments.structure import draw_supervision as draw
from experiments.structure import height_vocabulary as limit
from experiments.structure import predict_height_routing as src

STUDY = "bundle_choice"
SPEC = Path("docs/height-bundle-choice.md")
ARMS = ("joint", "height", "mode", "fixed", "prior", "shift")


def role(code):
    return code - 2 if code > 4 else code


def coverage(types, logs, table, receivers):
    """A column is one training instance, including all parallel edges."""
    if list(map(role, types)) != list(map(role, table.types)):
        return 0
    if (
        table.values[1:].shape != receivers.shape
        or not np.isfinite(receivers).all()
        or (receivers < 0).any()
    ):
        raise ValueError("Wrong receivers")
    ok = np.ones(len(receivers), dtype=bool)
    for j, (c, r) in enumerate(zip(types, logs, strict=True)):
        if not c:
            continue
        t = table.values[1:, j]
        v = emit((role(c), r), 0)[2]
        ok &= abs(t - v) * receivers[:, j] / (t + int(c < 3)) <= 3
    return int(ok.sum())


def options(col, entries, rows, cases):
    targets = []
    proposals = []
    for h, (types, mid, n) in enumerate(entries):
        logs = np.zeros((n, len(types)))
        sizes = np.zeros_like(logs)
        ids = None
        for j, c in enumerate(types):
            if c:
                order, t, r = zip(*cases.pop((col, tuple(types), j)), strict=True)
                if ids is not None and ids != order:
                    raise ValueError("Mismatched design order")
                ids = order
                logs[:, j] = t
                sizes[:, j] = r
        if ids is None:
            ids = range(n)
        sample = Samples(entries[h], list(zip(ids, logs, strict=True)))
        targets.append((sample, sizes))
        menu = rows[col, h]
        if n != menu["n"]:
            raise ValueError("Changed training population")
        seen = set()
        for k in ("cover", "popular"):
            u = menu[k]
            if not (u["logs"][0] == mid and u["indices"][0] == -1):
                raise ValueError("Different median")
            for z in u["logs"]:
                if tuple(z) not in seen:
                    proposals.append((h, z))
                    seen.add(tuple(z))
    result = []
    for h, z in proposals:
        hits = [coverage(entries[h][0], z, s, r) for s, r in targets]
        if z == entries[h][1] and any(
            rows[col, h][k]["hits"][0] != hits[h] for k in ("cover", "popular")
        ):
            raise ValueError("Median hit count changed")
        result.append([h, z, hits])
    return result


def fit(data, paired, root):
    path = root / "typed_fit"
    m = read(path / "all/done.json")
    cfg = read(path / "protocol.json")["original"]
    menu = root / "compact_commands.json"
    if (
        digest(path / "all/done.json") != ORIGINAL
        or m["source"] != digest(path / "protocol.json")
        or digest(menu) != LOCK
        or read(menu)["fit"] != ORIGINAL
        or digest(data / "protocol.json") != cfg["data"]
        or digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Different training set or menus")
    rows = {(r["col"], r["class"]): r for r in read(menu)["rows"]}
    keys, vocab, y, offsets = train_rows(data, paired, cfg, 10000)
    if (keys, vocab) != vocabulary(m):
        raise ValueError("Bank changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        cases = collect(
            keys,
            vocab,
            y.numpy(),
            offsets,
            a["steps"],
            a["values"],
            np.load(data / "program.npy", allow_pickle=False),
        )
    out = [options(col, entries, rows, cases) for col, entries in enumerate(m["bank"])]
    if cases or sum(map(len, m["bank"])) != len(rows) or len(rows) != 3207:
        raise ValueError("Incomplete targets")
    return out


def select(entries, menu, z):
    owner = np.array([r[0] for r in menu])
    n = np.array([e[2] for e in entries])
    score = np.asarray([r[2] for r in menu], dtype=float) / n
    if not np.isfinite(z).all() or not np.all((score >= 0) & (score <= 1)):
        raise ValueError("Invalid support")
    mode = int(n.argmax())
    image = int(np.argmax(z))

    def winner(weights, preferred, fixed=False):
        mass = score @ (weights / weights.sum())
        return int(
            max(
                (j for j, h in enumerate(owner) if not fixed or h == preferred),
                key=lambda j: (
                    mass[j],
                    owner[j] == preferred,
                    menu[j][1] == entries[owner[j]][1],
                    -j,
                ),
            )
        )

    w = np.exp(z.astype(float) - np.max(z))
    return {
        "height": int(np.argmax(owner == image)),
        "mode": int(np.argmax(owner == mode)),
        "prior": winner(n, mode),
        "fixed": winner(w, image, True),
        "joint": winner(w, image),
    }


def predict(plan, dec, bank, menus, starts, z, shift):
    if "actions" not in plan:
        if "failure" not in plan:
            raise ValueError("Silent failure")
        return {"rules": {k: [] for k in ARMS}, "choices": {}}
    ids = dec.offsets[:-1] + np.asarray(plan["picks"])
    choices = {}
    for col in map(int, ids):
        if not bank[col]:
            continue
        sl = slice(starts[col], starts[col + 1])
        options = select(bank[col], menus[col], z[sl])
        options["shift"] = select(bank[col], menus[col], shift[sl])["joint"]
        choices[str(col)] = options
    rules = {}
    for k in ARMS:
        custom = bank.copy()
        raw = np.zeros_like(z)
        for key, r in choices.items():
            col = int(key)
            h, logs, _ = menus[col][r[k]]
            t, _, n = bank[col][h]
            custom[col] = bank[col].copy()
            custom[col][h] = [t, logs, n]
            raw[starts[col] + h] = 1
        v = src.dec.attach(dec, plan, custom, raw)
        if v["stitches"] != plan["stitches"] or v["slots"] != plan["slots"]:
            raise ValueError("Layout drift")
        rules[k] = v["operations"]
    if rules["height"] != plan["operations"] or rules["mode"] != plan["mode"]:
        raise ValueError("Unreproduced decisions")
    return {"rules": rules, "choices": choices}


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, paired, full, published):
    src.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
    receipt = out / "support.json"
    if not full:
        menus = fit(data, paired, root)
        if not published:
            record_json(receipt, menus)
        if menus != read(receipt):
            raise ValueError("Changed training support")
        print("candidates", sum(map(len, menus)), flush=True)
    else:
        menus = read(receipt)
    m, scores, sha = src.load_bank(
        root, features, data, serial, plain, tower, cells, limit.TRAINED
    )
    original = root / "typed_fit/all/done.json"
    old = read(original)
    if (
        sha != digest(paired / "paired.json")
        or digest(original) != ORIGINAL
        or digest(root / "compact_commands.json") != LOCK
        or any(m[k] != old[k] for k in ("keys", "vocab", "bank"))
    ):
        raise ValueError("Changed dictionary")
    keys, vocab = vocabulary(m)
    dec = src.dec.Decoder(keys, vocab)
    z = scores["height"][0]
    bank = m["bank"]
    starts = np.cumsum([0] + [max(1, len(e)) for e in bank])
    if z.shape != (500, starts[-1]):
        raise ValueError("Missing image input")

    def process(i, items, sig):
        return predict(
            items[0]["plans"]["height"],
            dec,
            bank,
            menus,
            starts,
            z[i - 1],
            z[(i - 1 + 250) % 500],
        )

    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": limit.TRAINED,
        "paired": sha,
        "archives": {"height_draw": limit.ARCHIVES["height_draw"]},
        "training": ORIGINAL,
        "menus": LOCK,
        "support": digest(receipt),
        "sources": [
            digest(Path(k.__file__)) for k in (draw, src, src.fit, src.dec, limit)
        ],
        "helpers": signature(
            (
                "train_amount_selector",
                "train_typed_links",
                "boundary_bundles",
                "dictionary_support",
                "train_reachable_vertex",
                "read_bundle_roles",
                "audit_bundle_counts",
                "plan_typed_links",
            )
        ),
    }
    draw.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "root",
        "tower",
        "cells",
        "paired",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
