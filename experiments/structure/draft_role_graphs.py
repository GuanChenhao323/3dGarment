"""Anonymous sewn-edge graphs on Free predictions with in-sample training topology."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import curve_params, plan
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_panel_vectors import backbone, load, sizes, topology
from train_reachable_vertex import lengths, prepare

from experiments.structure import execute_command_counts as archive

SPEC = Path("docs/draft-role-graph.md")
STUDY = "draft_role_graphs"
store = archive.store


def geometry(xy, counts, ports, k, ctrl, flags):
    """ports are in original stitch order, first side then second side."""
    if (
        len(ports) != 2 * len(flags)
        or len(xy) != sum(counts)
        or len(np.unique(ports)) != len(ports)
    ):
        raise ValueError("Bad seam inventory")
    xy = np.asarray(xy, dtype=np.float32)
    n = len(xy)
    panel = np.repeat(np.arange(len(counts)), counts)
    start = np.cumsum([0] + list(counts[:-1]))
    end = np.cumsum(counts) - 1
    nxt = np.arange(n) + 1
    nxt[end] = start
    degree = np.bincount(panel[ports], minlength=len(counts))
    order = np.argsort(ports)
    groups = panel[ports[order]]
    # Adjacent sewn edges skip any number of consecutive free edges.
    pos = np.arange(len(ports))
    after = pos + 1
    mask = np.r_[np.diff(groups) != 0, True]
    after[mask] -= degree[groups[mask]]
    inverse = np.argsort(order)
    adj = np.stack([order[np.argsort(after)[inverse]], order[after[inverse]]], axis=1)
    if np.any(panel[ports][adj] != panel[ports, None]):
        raise ValueError("Neighbor crosses panels")
    count = np.array(counts)[panel[ports]]
    gaps = (ports[adj[:, 1]] - ports - 1) % count
    if gaps.sum() != np.isin(panel, np.flatnonzero(degree)).sum() - len(ports):
        raise ValueError("Lost gap")
    a = xy[ports]
    b = xy[nxt[ports]]
    delta = b - a
    chord = np.linalg.norm(delta, axis=1)
    arc = lengths(
        torch.as_tensor(delta),
        torch.as_tensor(k),
        torch.as_tensor(ctrl, dtype=torch.float32),
    ).numpy()
    box = np.minimum.reduceat(xy, start, axis=0)
    extent = np.maximum.reduceat(xy, start, axis=0) - box
    w = extent[panel[ports]]
    mid = ((a + b) * 0.5 - box[panel[ports]]) / np.maximum(w, 1.0)
    unit = delta / np.maximum(chord[:, None], 0.1)
    ratio = np.log(np.maximum(arc, 0.1)) - np.log(
        np.maximum(arc[np.arange(len(ports)) ^ 1], 0.1)
    )
    x = np.column_stack(
        [
            mid,
            unit,
            np.log1p(w / 100.0),
            np.log1p(arc / 100.0),
            np.log1p(chord / 100.0),
            ratio,
            arc / np.maximum(chord, 0.1) - 1.0,
            np.eye(4)[k],
            np.log(count),
            np.log(degree[panel[ports]]),
            np.log1p(gaps[adj[:, 0]]),
            np.log1p(gaps),
            np.repeat(flags, 2),
        ]
    )
    if not np.isfinite(x).all() or x.shape != (len(ports), 19):
        raise ValueError("Invalid graph")
    return x.astype(np.float32), adj, arc.reshape(-1, 2)


def drawing(obj):
    panels = obj["panels"]
    counts = [len(p["edges"]) for p in panels]
    starts = dict(
        zip((p["name"] for p in panels), np.cumsum([0] + counts[:-1]), strict=True)
    )
    if len(starts) != len(counts):
        raise ValueError("Panel name collision")
    ports = np.array([starts[p] + j for a, b, _ in obj["stitches"] for p, j in (a, b)])
    xy = np.vstack([p["verts"] for p in panels])
    curves = [curve_params(e) for p in panels for e in p["edges"]]
    k, ctrl = zip(*(curves[h] for h in ports), strict=True)
    return geometry(
        xy,
        counts,
        ports,
        np.array(k),
        np.asarray(ctrl),
        [f for _, _, f in obj["stitches"]],
    )


def training(head, row, tokens):
    features, _, edges, k, ctrl, labels = row
    counts = sizes(tokens)
    top = topology(counts, edges, len(features))
    xy, _, _, _, arc, _ = head(features, edges, k, ctrl, None, False, top)
    names, stitches, opening = plan(tokens)
    offset = dict(zip(names, np.cumsum([0] + counts[:-1]), strict=True))
    ports = np.array([offset[p] + j for a, b, _ in stitches for p, j in (a, b)])
    if not np.array_equal(edges[:, 0].numpy(), ports):
        raise ValueError("Port order drift")
    g = geometry(
        xy.numpy(), counts, ports, k.numpy(), ctrl.numpy(), [f for _, _, f in stitches]
    )
    if not np.allclose(arc.numpy(), g[2], atol=0.001, rtol=1e-5):
        raise ValueError("Changed curve geometry")
    return g[0], g[1], labels.numpy(), opening


@torch.no_grad()
def run(
    features, data, serial, plain, relations, receiver, vectors, root, full, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    folder = root / STUDY
    net, x, cfg = backbone(features, data, serial, plain, "train")
    models, small = load(vectors, cfg, plain, relations, receiver)
    weights = [digest(d / "done.json") for d in (plain, relations, receiver, vectors)]
    if (
        small
        or weights != read(root / "draw/protocol.json")["weights"][:4]
        or cfg["paired"] != read(root / "height_draw/protocol.json")["paired"]
    ):
        raise ValueError("Changed generator")
    tag = {
        "paired": cfg["paired"],
        "data": digest(data / "protocol.json"),
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "weights": weights,
        "helpers": signature(
            (
                "train_panel_vectors",
                "train_reachable_vertex",
                "train_pair_readout",
                "train_stitch_vertex",
                "train_closed_lengths",
                "predict_pair_readout",
                "anonymous_pattern",
            )
        ),
    }
    if not published:
        folder.mkdir(exist_ok=True)
        record_json(folder / "protocol.json", tag)
    if read(folder / "protocol.json") != tag:
        raise ValueError("Training drift")
    if full and read(folder / "pilot.json")["n"] != 128:
        raise ValueError("Run pilot")
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, not full)
    print("prepared", len(cache), flush=True)
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        tokens = f["steps"][:, 0]
    labels = np.stack(
        [
            np.load(data / (k + ".npy"), allow_pickle=False)
            for k in ("geometry", "program")
        ],
        axis=1,
    )
    nodes = []
    edges = []
    y = []
    sizes_seq = [0]
    for row, (a, b) in zip(cache, pairwise(offsets), strict=True):
        q, adj, target, idx = training(models["free"], row, tokens[a:b].tolist())
        if not np.array_equal(target, labels[a + np.asarray(idx)]):
            raise ValueError("Label order drift")
        nodes.append(q)
        edges.append(adj + sizes_seq[-1])
        y.append(target)
        sizes_seq.append(sizes_seq[-1] + len(q))
        if len(y) % 2000 == 0:
            print(len(y), flush=True)
    arrays = {
        "nodes": np.concatenate(nodes),
        "adj": np.concatenate(edges),
        "target": np.concatenate(y),
        "offsets": np.asarray(sizes_seq),
    }
    if len(y) != (10000 if full else 128) or (full and sizes_seq[-1] != 603324):
        raise ValueError("Cohort")
    part = "all" if full else "pilot"
    file = folder / (part + ".npz")
    if not published and not file.exists():
        with file.open("xb") as out:
            np.savez(out, **arrays)
    with np.load(file, allow_pickle=False) as z:
        if any(not np.array_equal(z[k], v) for k, v in arrays.items()):
            raise ValueError("Unstable graphs")
    receipt = {
        "source": digest(folder / "protocol.json"),
        "n": len(y),
        "seams": len(arrays["target"]),
        "arrays": digest(file),
    }
    meta = folder / (part + ".json")
    if not published:
        record_json(meta, receipt)
    if read(meta) != receipt:
        raise ValueError("Receipt drift")
    print(part, receipt, digest(meta), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "vectors",
        "root",
    ):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
