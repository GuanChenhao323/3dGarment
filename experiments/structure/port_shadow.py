"""Build disjoint training lists of candidate panel assemblies with a shadow generator."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np
import torch
from direct_gather_mode import finish
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import port_neighborhood as src

base = src.base
model = src.model
assembly = src.src
profiles = assembly.src
search = profiles.search
vis = model.image.vis
STUDY = model.STUDY + "/shadow"
SPEC = Path("docs/port-shadow.md")
FIT = 8000
N = 2000


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "source": src.protocol(features, paired),
        "spec": digest(SPEC),
        "fit": FIT,
        "queries": N,
    }


def normalize(x, n):
    if not 0 < n < len(x):
        raise ValueError("Invalid fit block")
    a = x.astype(float)
    return ((a - a[:n].mean(0)) / a[:n].std(0).clip(0.01)).clip(-5, 5)


def inputs(features, tower, cells):
    manifest = vis.locked(features / "done.json", vis.x.FEATURES)
    projected = vis.locked(features / "protocol.json", manifest["source"])
    frozen = vis.locked(tower / "done.json", vis.TOWER)
    origin = vis.locked(tower / "protocol.json", frozen["source"])
    raw = vis.locked(cells / "protocol.json", vis.CELLS)
    if (
        projected["source"] != vis.TOWER
        or origin["source"] != vis.CELLS
        or raw["paired"] != vis.x.PAIRING
        or raw["code"] != projected["helpers"]["mate_image_features"]
        or raw["width"] != 1440
    ):
        raise ValueError("Feature provenance")
    total = FIT + N
    blocks = []
    for start, path in vis.parts(cells, "train", total):
        meta = vis.locked(
            (features / path.name).with_suffix(".json"), manifest["files"][path.name]
        )
        if meta["renders"] != read(path.with_suffix(".json"))["renders"]:
            raise ValueError("Image order")
        blocks.append(vis.validate(path, min(128, total - start)))
    return np.concatenate(blocks), vis.regions(tower, features, "train", total).reshape(
        total, -1
    )


def weights(features, tower, cells):
    grid, regions = inputs(features, tower, cells)
    k = vis.x.kernel(normalize(grid, FIT), 6)
    k += vis.x.kernel(normalize(regions, FIT), 4)
    return model.image.weights(k * 0.5, np.arange(FIT), np.arange(FIT, FIT + N))


def lists(opts, x, bank, factors, fs):
    result = [{"plans": [], "limits": 0, "nodes": 0} for _ in x]
    seen = [set() for _ in x]
    for k in range(1, 5):
        adjusted = x.copy()
        for i, r in enumerate(result):
            if k > 1:
                used = {(p, v) for graph in seen[i] for p, v in graph}
                adjusted[i] += profiles.bonus(fs, used)
        prices = search.prices(adjusted, factors)
        for i, r in enumerate(result):
            if len(r["plans"]) != k - 1:
                continue
            ranked, n, stop = search.search(factors, adjusted[i], prices[i], k=k)
            r["nodes"] += n
            r["limits"] += int(stop)
            for _, ids in ranked:
                plan = model.assemble([opts[j] for j in ids], bank, True)
                key = profiles.cert.graph(plan)
                if key in seen[i]:
                    continue
                seen[i].add(key)
                r["plans"].append(plan)
                break
    return result


def generate(features, paired, tower, cells, ids, first):
    w = weights(features, tower, cells)
    if w.shape != (N, FIT):
        raise ValueError("Unexpected split")
    raw, bank = model.train(paired, FIT)
    if any(i < 0 or i >= FIT for group in raw.values() for i in group):
        raise ValueError("Label leakage")
    opts, x, _ = model.prepare(raw, w, True)
    factors = search.factorize(opts)
    fs = [
        profiles.feature(p, profiles.cert.menus.signature(v), "named") for p, v in opts
    ]
    idx = {v: j for j, v in enumerate(opts)}
    local = src.reader.tables(raw, w)[1]
    table = src.fit(raw, w)
    print("fit", FIT, len(opts), len(idx), flush=True)
    for start in range(0, len(ids), 100):
        batch = ids[start : start + 100]
        mat = x[[i - 1 for i in batch]]
        proposals = lists(opts, mat, bank, factors, fs)
        if first:
            check = profiles.predict(opts, mat, bank, True, None)
            if any(
                a["plans"] != b["named"]["plans"]
                for a, b in zip(proposals, check, strict=True)
            ):
                raise ValueError("Search replay mismatch")
        for i, case in zip(batch, proposals, strict=True):
            z = {"items": [], "cap": 0, "old": None}
            if case["plans"]:
                prior = assembly.draw(case, idx, x, bank, local, i - 1)
                z = src.draw(case, prior, idx, x, bank, local, table, i - 1)
                for item in z["items"]:
                    item["scores"].pop("shift")
                z["picked"].pop("shift")
            yield {"rank": i, "train_index": FIT + i, "proposal": case, **z}


def run(features, root, paired, tower, cells, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    spec = protocol(features, paired)
    if first:
        record_json(out / "protocol.json", spec)
    if read(out / "protocol.json") != spec:
        raise ValueError("Protocol drift")
    if not first:
        base.check(out, "first")
    part = "first" if first else "all"
    if published:
        base.check(out, part)
    files = {}
    totals = Counter()
    t = process_time()
    ids = PILOT if first else range(1, N + 1)
    for i, r in zip(
        ids, generate(features, paired, tower, cells, ids, first), strict=True
    ):
        f = out / f"case_{i:03d}.json"
        obj = {**r, "source": digest(out / "protocol.json")}
        if r["rank"] != i:
            raise ValueError("Order drift")
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Changed output")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        totals.update(
            {
                "limit": r["proposal"]["limits"],
                "short": int(len(r["proposal"]["plans"]) < 4),
                "empty": int(not r["items"]),
                "cap": r["cap"],
                "items": len(r["items"]),
            }
        )
        if i % 100 == 0:
            print(i, round(process_time() - t, 1), dict(totals), flush=True)
    if not published:
        finish(out, part, files)
    print(part, digest(out / part / "done.json"), dict(totals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(key, type=Path)
    for label in ("first", "published"):
        p.add_argument("--" + label, action="store_true")
    run(**vars(p.parse_args()))
