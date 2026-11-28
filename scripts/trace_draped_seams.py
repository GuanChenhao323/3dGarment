"""Join frozen 2D seam traces to native Warp OBJ seam curves in the body frame."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from native_stitch_indices import load_indexed_native


def read_obj(path):
    points, faces = [], []
    with path.open() as stream:
        for line in stream:
            if line.startswith("v "):
                points.append([float(x) for x in line.split()[1:4]])
            if line.startswith("f "):
                faces.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    points, faces = np.asarray(points) * 10, np.asarray(faces)
    if faces.shape[1] != 3 or faces.min() < 0 or faces.max() >= len(points) or not np.isfinite(points).all():
        raise ValueError(f"Invalid native triangle OBJ: {path}")
    return points, faces


def extract_curves(directory, sid, include_rest=False):
    vertices, faces = read_obj(directory / f"{sid}_sim.obj")
    initial, initial_faces = read_obj(directory / f"{sid}_boxmesh.obj")
    if len(initial) != len(vertices) or not np.array_equal(faces, initial_faces):
        raise ValueError("Native simulator changed vertex indexing or face order")
    labels = (directory / f"{sid}_sim_segmentation.txt").read_text().splitlines()
    return labeled_curves(vertices, faces, initial, labels, include_rest)


def labeled_curves(vertices, faces, initial, labels, include_rest=False):
    """Recover each connected stitch polyline using the mesh's material vertex labels."""
    if len(labels) != len(vertices):
        raise ValueError("Vertex label count differs from mesh vertices")
    by_label = defaultdict(set)
    for index, line in enumerate(labels):
        for token in line.strip().split(","):
            if token.startswith("stitch_"):
                by_label[int(token[7:])].add(index)
    edges = np.unique(
        np.sort(np.concatenate([faces[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))]), axis=1), axis=0
    )
    curves = {}
    for label, indices in by_label.items():
        membership = np.zeros(len(vertices), dtype=bool)
        membership[list(indices)] = True
        seam_edges = edges[membership[edges].all(axis=1)]
        graph = {i: set() for i in indices}
        for a, b in seam_edges:
            graph[a].add(b)
            graph[b].add(a)
        tips = [i for i, adj in graph.items() if len(adj) == 1]
        if len(tips) not in (0, 2) or any(len(adj) not in (1, 2) for adj in graph.values()):
            continue
        current = min(tips or indices)
        order = [current]
        while graph[current]:
            other = min(graph[current])
            graph[current].remove(other)
            graph[other].remove(current)
            order.append(other)
            current = other
        if len(order) != len(seam_edges) + 1:
            continue
        curves[label] = (initial[order], vertices[order]) if include_rest else vertices[order]
    return curves


def directed(source, target):
    """Arc-length midpoint quadrature with exact point-to-polyline distances."""
    source_delta = np.diff(source, axis=0)
    lengths = np.linalg.norm(source_delta, axis=1)
    keep = lengths > 0
    lengths = lengths[keep]
    if not len(lengths):
        raise ValueError("Zero source arc length")
    ends = np.cumsum(lengths)
    positions = ends[-1] * ((np.arange(256) + 0.5) / 256)
    segment = np.searchsorted(ends, positions)
    t = (positions - np.r_[0, ends[:-1]][segment]) / lengths[segment]
    probes = source[:-1][keep][segment] + t[:, None] * source_delta[keep][segment]
    spans = np.diff(target, axis=0)
    norm2 = (spans * spans).sum(axis=1)
    keep = norm2 > 0
    if not keep.any():
        raise ValueError("Zero target arc length")
    spans = spans[keep]
    offset = probes[:, None, :] - target[:-1][keep][None, :, :]
    t = np.clip(np.einsum("ijk,jk->ij", offset, spans) / norm2[keep], 0, 1)
    distances = np.linalg.norm(offset - t[:, :, None] * spans, axis=2).min(axis=1)
    return {
        "mean_mm": float(distances.mean()),
        "p95_mm": float(np.quantile(distances, 0.95)),
        "source_arclength_mm": float(ends[-1]),
    }


def get_curves(base, sid, arm):
    record = json.loads((base / sid / arm / "result.json").read_text())
    if record.get("failure"):
        return {}
    mesh = Path(record["drape"]["final_mesh"])
    return extract_curves(mesh.parent, sid)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("simulations", "reference", "spec", "traces", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
    native = json.loads(args.spec.read_text())
    if native["properties"]["units_in_meter"] != 100:
        raise ValueError("Expected native centimetres")
    _, indexed = load_indexed_native(native)
    sid = args.spec.name.removesuffix("_specification.json")
    record = json.loads((args.simulations / sid / "native/result.json").read_text())
    gid = record["protocol"]["id"]
    with args.traces.open() as f:
        trace = next(r for r in map(json.loads, f) if r["id"].split(":")[0] == gid)
    index = {tuple(sorted((s.a, s.b))): i for i, s in indexed.items()}
    if len(index) != len(indexed):
        raise ValueError("Stitch order or uniqueness mismatch")
    ref = get_curves(args.reference, sid, "native")
    arms = {arm: get_curves(args.simulations, sid, arm) for arm in ("native", "raw", "model", "length")}
    output = []
    for row in trace["seams"]:
        key = tuple(sorted(map(tuple, row["pair"])))
        stitch = index[key]
        metrics = {}
        for arm, curves in arms.items():
            if stitch in ref and stitch in curves:
                metrics[arm] = [directed(curves[stitch], ref[stitch]), directed(ref[stitch], curves[stitch])]
            else:
                metrics[arm] = None
        output.append({"native_stitch": stitch, "two_dimensional": row, "drape": metrics})
    with args.out.open("x") as f:
        json.dump(
            {
                "id": gid,
                "reference": str(args.reference.resolve()),
                "arms": str(args.simulations.resolve()),
                "reference_arm": "native",
                "seams": output,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
