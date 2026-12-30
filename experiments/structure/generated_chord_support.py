"""Check which predicted training panels have unique sewn-edge geometry targets."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from extract_frozen_vision import verify
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from score_anonymous_beam import shape
from stitch_topology import contour_key

from experiments.structure import predict_boundary_energy as model
from experiments.structure import signed_panel_cost as search

graph = search.graph
reg = model.fit.reg
dec = model.dec
SPEC = Path("docs/generated-chord-support.md")
STUDY = "generated_chord_support"
FIT = "e2621e6ccc68e22dc64a17e68f34da304a39ab06a383b5683c6199cc2af4ebf2"


def port(data):
    sizes, seams = data
    return graph.port_system({k: range(n) for k, n in sizes.items()}, seams)


def viable(cost):
    if (
        not cost.size
        or cost.shape[0] != cost.shape[1]
        or cost[linear_sum_assignment(cost)].any()
    ):
        return []
    result = []
    for i, j in zip(*np.where(cost == 0), strict=True):
        rest = np.delete(np.delete(cost, i, axis=0), j, axis=1)
        if not rest.size or not rest[linear_sum_assignment(rest)].any():
            result.append((i, j))
    return result


def unique(a, b):
    left, right = search.components(a), search.components(b)
    pairs = {}
    cost = np.ones((len(left), len(right)), int)
    for i, l in enumerate(left):
        for j, r in enumerate(right):
            links = [m for _, m in search.options(a, b, l, r)]
            if links:
                pairs[i, j] = links
                cost[i, j] = 0
    allowed = viable(cost)
    if not allowed:
        return None
    choices = defaultdict(set)
    for key in allowed:
        for mapping in pairs[key]:
            for x, y in mapping.items():
                choices[x].add(y)
    if set(choices) != set(a[2]):
        raise ValueError("Partial match")
    return {x: next(iter(v)) for x, v in choices.items() if len(v) == 1}


def describe(pred, truth):
    if pred is None:
        return {"status": "reject"}
    x, y = shape(pred), shape(truth)
    a, b = port(x), port(y)
    match = unique(a, b)
    equal = contour_key(*x) == contour_key(*y)
    if (match is not None) != (graph.signature(a) == graph.signature(b)):
        raise ValueError("Different signed partitions")
    if equal and match is None:
        raise ValueError("Exact without signed")
    labels = match or {}
    panels = [
        k for k, edges in a[0].items() if edges and all(t in labels for t in edges)
    ]
    return {
        "status": ("exact" if equal else "sewn" if match is not None else "miss"),
        "identical": int(pred == truth),
        "panels": len(a[0]),
        "ports": len(a[2]),
        "unique_ports": len(labels),
        "unique_panels": len(panels),
        "whole": int(len(panels) == len(a[0])),
        "targets": [[list(x), list(labels[x])] for x in sorted(labels)],
    }


def visual(features, tower, cells, n, state):
    # Training feature loader restricted to a whole number of cached blocks.
    done = read(tower / "done.json")
    if read(features / "protocol.json")["source"] != digest(
        tower / "done.json"
    ) or done["source"] != digest(tower / "protocol.json"):
        raise ValueError("Changed tower")
    chunks = []
    for _, p in reg.parts(tower, "train", n):
        tile = cells / p.name
        info = read((features / p.name).with_suffix(".json"))
        if (
            digest(p.with_suffix(".json")) != done["files"][p.name]
            or info["stamp"] != digest(features / "protocol.json")
            or info["renders"] != read(tile.with_suffix(".json"))["renders"]
        ):
            raise ValueError("Unpaired features")
        z = verify(p, reg.BLOCK, done["source"], info["renders"]).reshape(reg.BLOCK, -1)
        chunks.append(np.concatenate((z, reg.validate(tile, reg.BLOCK)), axis=1))
    x = torch.from_numpy(
        ((np.concatenate(chunks) - state["mean"]) / state["std"]).clip(-5, 5)
    )
    if (
        not x.isfinite().all()
        or len(x) != n
        or not torch.equal(
            x[:128], reg.visual(features, tower, cells, "train", 128, state)[0]
        )
    ):
        raise ValueError("Feature mismatch")
    return x


def tables(rows):
    stats = []
    for group in ("all", "exact", "sewn", "miss", "reject"):
        sub = [r for r in rows if group == "all" or r["status"] == group]
        stats.append(
            {
                "group": group,
                "n": len(sub),
                **{
                    k: sum(r.get(k, 0) for r in sub)
                    for k in (
                        "identical",
                        "panels",
                        "ports",
                        "unique_ports",
                        "unique_panels",
                        "whole",
                    )
                },
            }
        )
    s = stats[2]
    gate = {
        "whole": s["whole"],
        "panels": s["unique_panels"],
        "choice": "whole"
        if s["whole"] >= 32
        else "partial"
        if s["unique_panels"] >= 100
        else "other",
    }
    return {"chord_support.csv": stats, "chord_choice.csv": [gate]}


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, full, published):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    path = root / model.fit.STUDY / "all"
    hist = root / "regional_fit/all"
    m = read(hist / "done.json")
    record = read(path / "done.json")
    src = data / "shapes.npz"
    if (
        digest(path / "done.json") != FIT
        or record["source"] != digest(path.parent / "protocol.json")
        or read(path.parent / "protocol.json")
        != model.fit.stamp(root, features, tower, cells, cfg)
        or record["orders"] != cfg["orders"]
        or record["n"] != 10000
        or digest(src) != read(data / "protocol.json")["files"][src.name]
        or any(digest(hist / (k + ".npy")) != m["state"][k] for k in ("mean", "std"))
    ):
        raise ValueError("Training context drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": FIT,
        "protocol": digest(path.parent / "protocol.json"),
        "regional": digest(hist / "done.json"),
        "data": digest(src),
        "paired": cfg["paired"],
        "modules": [
            digest(Path(k.__file__))
            for k in (graph, search, model, model.prior, dec, reg)
        ],
        "helpers": dec.signature(
            (
                "stitch_topology",
                "score_anonymous_beam",
                "anonymous_pattern",
                "train_quadrant_plans",
                "mate_image_features",
                "decode_boundary_bundles",
                "plan_typed_links",
                "propose_bundle_graphs",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Protocol mismatch")
    n = 1024 if full else 128
    state = {
        k: np.load(hist / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    x = visual(features, tower, cells, n, state)
    parent = torch.tensor(m["parent"])
    net = dec.restore(
        model.fit.prior.controls.make(m["width"], record["bands"]), path, "joint"
    )
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    decoder = dec.Decoder(keys, vocab)
    checker = dec.Search(keys, vocab)
    plans = []
    for chunk in x.split(128):
        z = model.prior.logits(net, chunk, False)
        scores = {"joint": (z.numpy(), dec.pool(z, parent, len(m["bank"])).numpy())}
        for i in range(len(chunk)):
            v = model.prior.predict(i, scores, decoder, checker, m["bank"])["joint"]
            plans.append(v.get("actions"))
        print("decoded", len(plans), flush=True)
    with np.load(src, allow_pickle=False) as f:
        offsets = f["offsets"][: n + 1]
        seq = f["steps"][:, 0]
    rows = []
    for i, p in enumerate(plans):
        truth = seq[offsets[i] : offsets[i + 1]].tolist()
        rows.append({"rank": i + 1, "actions": p, **describe(p, truth)})
    for part, sub in (
        [("first", rows[:128]), ("all", rows)] if full else [("first", rows)]
    ):
        folder = out / part
        write = not published and (not full or part == "all")
        if write:
            folder.mkdir(exist_ok=True)
            record_json(folder / "plans.json", sub)
        if read(folder / "plans.json") != sub:
            raise ValueError("Generated plan or transfer drift")
        files = {"plans.json": digest(folder / "plans.json")}
        for name, table in tables(sub).items():
            f = folder / name
            expected = render(table)
            if write and not f.exists():
                f.write_bytes(expected)
            if f.read_bytes() != expected or (
                full
                and published
                and part == "all"
                and Path("reports", name).read_bytes() != expected
            ):
                raise ValueError("Aggregate changed")
            files[name] = digest(f)
        done = {"source": digest(out / "protocol.json"), "n": len(sub), "files": files}
        if write:
            record_json(folder / "done.json", done)
        if read(folder / "done.json") != done:
            raise ValueError("Receipt mismatch")
        print(part, digest(folder / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "tower", "cells"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
