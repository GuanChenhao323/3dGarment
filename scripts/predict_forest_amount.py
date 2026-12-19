"""Choose numerical instructions with empirical joint coverage on paired training examples."""

import argparse
import math
from pathlib import Path

import numpy as np
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_bundle_axis import load_fit
from fit_edge_budgets import hidden
from grade_bundle_axis import make_grid
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_bundle_axis import SOURCES as DRAW
from predict_bundle_axis import addresses
from predict_bundle_forest import maximize
from predict_stitch_program import digest, read
from repeat_typed_grade import ALL
from seam_fragments import signature
from train_amount_selector import collect

from sewable.gen.stitch_program import compact

SOURCES = {**DRAW, "forest_draw": "predict_bundle_forest"}
POLICIES = ("median", "local", "pair", "product", "image", "shift")


def empirical(data, paired, cfg, bank, grid, n):
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    if n == 10000 and compact([keys, vocab]) != compact([bank["keys"], bank["vocab"]]):
        raise ValueError("Changed options")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        cases = collect(
            keys,
            vocab,
            y.numpy(),
            offsets,
            z["steps"],
            z["values"],
            np.load(data / "program.npy", allow_pickle=False),
        )

    def lookup(keys, vocab):
        return [
            (tuple(k), compact(v)) for k, g in zip(keys, vocab, strict=True) for v in g
        ]

    idx = {k: i for i, k in enumerate(lookup(bank["keys"], bank["vocab"]))}
    remap = [idx[k] for k in lookup(keys, vocab)]
    labels = {
        (h, tuple(t)): j
        for h, e in enumerate(bank["bank"])
        for j, (t, _, _) in enumerate(e)
    }
    result = {}
    seen = 0
    for (u, types, p), rows in sorted(cases.items()):
        h = remap[u]
        key = h, labels[h, types]
        ids, logs, length = (np.array(z) for z in zip(*rows, strict=True))
        _, median, count = bank["bank"][h][key[1]]
        if n == 10000 and (len(ids) != count or median[p] != np.median(logs)):
            raise ValueError("Changed numeric cell")
        seen += len(ids)
        if len(grid[key]) == 1:
            continue
        ratio = np.exp(logs)
        target = ratio - int(types[p] < 3)
        amounts = np.array([v[p][2] for v in grid[key]])
        hits = np.abs(target[:, None] - amounts) * length[:, None] <= 3 * ratio[:, None]
        if key in result:
            orig, other = result[key]
            if not np.array_equal(ids, orig):
                raise ValueError("Unpaired clauses")
            hits &= other
        if np.any(np.diff(ids) <= 0):
            raise ValueError("Unsorted")
        result[key] = (ids, hits.astype(bool))
    if n == 10000 and (
        seen != 77669 or set(result) != {k for k, v in grid.items() if len(v) > 1}
    ):
        raise ValueError("Missing training clauses")
    print(n, seen, len(result), flush=True)
    return result


def nearest(sim, ids):
    k = max(32, math.ceil(math.sqrt(len(ids))))
    if sim is None or len(ids) <= k:
        return slice(None)
    return np.argsort(-sim[ids], kind="stable")[:k]


def select(cells, links, sim=None, product=False):
    scores = {}
    active = set()
    for p, q in links:
        if p not in cells or q not in cells:
            continue
        a, x = cells[p]
        b, y = cells[q]
        both, i, j = np.intersect1d(a, b, assume_unique=True, return_indices=True)
        if len(both) < 32:
            continue
        ix = nearest(sim, both)
        left = x[i[ix]].astype(float)
        right = y[j[ix]].astype(float)
        scores[p, q] = (
            np.outer(left.mean(0), right.mean(0))
            if product
            else left.T @ right / len(left)
        )
        active.update((p, q))
    unary = {
        k: np.zeros(x.shape[1]) if k in active else x[nearest(sim, ids)].mean(0)
        for k, (ids, x) in cells.items()
    }
    return maximize(unary, scores), len(scores)


def predict(v, roles, model, train, sim, shift):
    slots = addresses(v, model)
    choices = roles["choices"]["forest"]
    idx = {h: j for (h, _, _), j in zip(slots, choices, strict=True)}
    cells = {h: train[h, j] for h, j in idx.items() if (h, j) in train}
    links = roles["links"]
    pair, n = select(cells, links)
    t = {
        "median": {},
        "local": select(cells, [])[0],
        "pair": pair,
        "product": select(cells, links, product=True)[0],
        "image": select(cells, links, sim)[0],
        "shift": select(cells, links, shift)[0],
    }
    return {
        "links": n,
        "variable": len(cells),
        "indices": {m: [t[m].get(h, 0) for h, _, _ in slots] for m in POLICIES},
    }


def unit(x):
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all():
        raise ValueError("Invalid feature")
    return x


def run(features, data, serial, plain, paired, root, first, published):
    private(root)
    _, _, _, _, cfg, x = hidden(features, data, serial, plain, root, "train")
    _, _, _, _, valid, v = hidden(features, data, serial, plain, root, "val")
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    m = src["forest_draw"][0]
    bank = root / "typed_fit/all/done.json"
    if not (
        m["base"] == digest(bank)
        and cfg["paired"] == m["paired"] == valid["paired"]
        and digest(data / "program.npy")
        == read(data / "protocol.json")["files"]["program.npy"]
        and all(digest(root / k / "all/done.json") == m["origin"][k] for k in DRAW)
    ):
        raise ValueError("Changed training set")
    model = read(bank)
    grid = make_grid(model["bank"], load_fit(root, data, cfg))
    if first or published:
        empirical(data, paired, cfg, model, grid, 128)
    train = empirical(data, paired, cfg, model, grid, 10000)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *SOURCES.values(),
                "train_amount_selector",
                "train_reachable_vertex",
                "boundary_bundles",
                "fit_edge_budgets",
                "fit_bundle_axis",
                "grade_bundle_axis",
                "predict_bundle_axis",
                "marginal_draw",
            )
        ),
        "spec": digest(Path("docs/forest-amount.md")),
        "paired": cfg["paired"],
        "origin": {k: digest(root / k / "all/done.json") for k in src},
        "fit": digest(root / "axis_fit/full.json"),
    }
    out = root / "forest_numbers"
    similarity = unit(v) @ unit(x).T
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        a, b, d = (checked(root / k, f, i) for k, (_, f) in src.items())
        if any(d["input"][k] != sig[k] for k in DRAW):
            raise ValueError("Different plans")
        runs = {
            s: predict(
                (a["plans"] if s == ALL[0] else b["plans"][s])["typed"],
                d["runs"][s],
                model,
                train,
                similarity[i - 1],
                similarity[i % 500],
            )
            for s in ALL
        }
        rows.append({"rank": i, "input": sig, "runs": runs})
    part = "first" if first else "all"
    if not published:
        seal(out, meta, rows, first)
    old, idx = inputs(out, part, Path(__file__).stem)
    if old != meta:
        raise ValueError("Changed setup")
    for r in rows:
        if checked(out, idx, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed decisions")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
