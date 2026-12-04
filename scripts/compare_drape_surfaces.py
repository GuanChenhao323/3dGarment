"""Compare two garment surfaces in their shared body frame, in millimetres."""

import argparse
import json
from pathlib import Path

import igl
import numpy as np
import trimesh


def read_surface(path, scale):
    mesh = trimesh.load(path, process=False, force="mesh")
    vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float64) * scale
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    if not np.isfinite(vertices).all() or not len(faces):
        raise ValueError(f"Invalid surface {path}")
    return vertices, faces


def sample_points(source, samples, seed, *, return_faces=False):
    v, f = source
    triangles = v[f]
    double_area = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(f), size=samples, p=double_area / double_area.sum())
    selected = triangles[indices]
    uv = rng.uniform(size=(samples, 2))
    uv[uv.sum(axis=1) > 1] = 1.0 - uv[uv.sum(axis=1) > 1]
    points = (
        selected[:, 0]
        + uv[:, 0, None] * (selected[:, 1] - selected[:, 0])
        + uv[:, 1, None] * (selected[:, 2] - selected[:, 0])
    )
    return (points, indices) if return_faces else points


def directed(source, destination, samples, seed):
    squared, _, _ = igl.point_mesh_squared_distance(sample_points(source, samples, seed), *destination)
    dist = np.sqrt(np.maximum(squared, 0))
    return {
        "mean_mm": float(np.mean(dist)),
        "rms_mm": float(np.sqrt(np.mean(squared))),
        "p95_mm": float(np.percentile(dist, 95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-unit-mm", type=float, required=True)
    parser.add_argument("--samples", type=int, default=20000)
    args = parser.parse_args()
    if min(args.samples, args.candidate_unit_mm, args.reference_unit_mm) <= 0:
        parser.error("Scale factors and sample count must be positive")
    candidate = read_surface(args.candidate, args.candidate_unit_mm)
    reference = read_surface(args.reference, args.reference_unit_mm)
    report = {"samples_per_direction": args.samples, "coordinate_alignment": "none"}
    for name, mesh in (("candidate", candidate), ("reference", reference)):
        vertices, faces = mesh
        report[name] = {
            "faces": len(faces),
            "y_range_mm": [float(vertices[:, 1].min()), float(vertices[:, 1].max())],
        }
    report["candidate_to_reference"] = directed(candidate, reference, args.samples, 0)
    report["reference_to_candidate"] = directed(reference, candidate, args.samples, 1)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
