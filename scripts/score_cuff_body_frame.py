"""Compare cuff drapes in the fixed simulator body frame, using two native repeats."""

import argparse
import csv
import json
from functools import cache
from pathlib import Path
from statistics import mean

import igl
import numpy as np
import yaml
from cuff_seam_placement import arc_center
from test_frozen_seam_memory import sha
from trace_mirror_drape_changes import curves


def sample_arc(points):
    length = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = length > 0
    ends = np.cumsum(length[keep])
    positions = (np.arange(128) + 0.5) * ends[-1] / 128
    i = np.searchsorted(ends, positions)
    t = (positions - np.r_[0, ends[:-1]][i]) / length[keep][i]
    return points[:-1][keep][i] + t[:, None] * np.diff(points, axis=0)[keep][i]


def body_model(path):
    obj = path / "mean_all.obj"
    seg = path / "ggg_body_segmentation.json"
    if (sha(obj), sha(seg)) != (
        "f6b2bdf2881b839089a6da06c39e63993a77607939b21522ae906c0131fa54d9",
        "b0b29f76507c2cf1684332285a78b8b617551e7d466fc3ca4b4c6e7fc0e506b2",
    ):
        raise ValueError("Different body or segmentation")
    vertices, faces = igl.read_triangle_mesh(str(obj))
    vertices *= 1000  # native body is metres; solver scales to cm, scores use mm
    if vertices[:, 1].min() != 0:
        raise ValueError("Body and cloth would need a floor shift")
    axes = {}
    labels = json.loads(seg.read_bytes())
    for side in ("left", "right"):
        arm = vertices[labels[side + "_arm"]]
        axis = np.linalg.svd(arm - arm.mean(axis=0), full_matrices=False)[2][0]
        axes[int(np.sign(arm[:, 0].mean()))] = axis
    return vertices, faces, axes


def features(folder, arm, vertices, faces):
    coords = {
        (key, phase): points
        for key, pair in curves(folder, arm).items()
        for phase, points in zip(("initial", "final"), pair, strict=True)
    }
    samples = np.concatenate([sample_arc(v) for v in coords.values()])
    squared, _, _ = igl.point_mesh_squared_distance(samples, vertices, faces)
    gaps = np.sqrt(squared).reshape(len(coords), 128).mean(axis=1)
    return {
        k: (arc_center(v), gap)
        for (k, v), gap in zip(coords.items(), gaps, strict=True)
    }


@cache
def verified_config(config):
    options = yaml.safe_load(config.read_bytes())["sim"]["config"]["options"]
    if options["enable_body_smoothing"]:
        raise ValueError("Collider geometry changes during the run")
    return sha(config)


def score(root, body, fresh, dataset):
    vertices, faces, axes = body_model(body)
    registration = json.loads((root / "protocol.json").read_bytes())
    manifest = fresh / "protocol.json"
    if sha(manifest) != registration["source"]:
        raise ValueError("Input roster changed")
    ids = json.loads(manifest.read_bytes())["ids"]
    with (root / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    for rank in registration["ranks"]:
        group = [r for r in rows if r["rank"] == str(rank)]
        batch, avatar, _ = ids[rank - 1].split(":")[0].split("__")
        config = dataset / batch / avatar / ("dataset_properties_" + avatar + ".yaml")
        if avatar != "default_body":
            raise ValueError("Different collider protocol")
        config_sha = verified_config(config)
        folder = root / str(rank)
        cache = {}
        for arm in {r["arm"] for r in group if not r["failure"]}:
            if (
                json.loads((folder / arm / "inputs.json").read_bytes())["config"]
                != config_sha
            ):
                raise ValueError("Simulation configuration changed")
            cache[arm] = features(folder, arm, vertices, faces)
        methods = {
            "baseline": ("interval", "interval_repeat"),
            "mirror": ("interval_mirror", "interval_mirror_repeat"),
            "native_repeat": ("repeat",),
        }
        for label, arms in methods.items():
            if any(arm not in cache for arm in arms):
                yield {"rank": rank, "method": label, "failure": "missing_drape"}
                continue
            for phase in ("initial", "final"):
                values = []
                for arm in arms:
                    for ref in (
                        ("repeat", "repeat2")
                        if label != "native_repeat"
                        else ("repeat2",)
                    ):
                        for k, (c, g) in cache[arm].items():
                            if k[1] != phase:
                                continue
                            d, h = cache[ref][k]
                            side = int(np.sign(d[0]))
                            if abs(d[0]) < 80 or np.sign(c[0]) != side:
                                raise ValueError("Ambiguous arm hemisphere")
                            axis = axes[side]
                            diff = c - d
                            along = np.dot(diff, axis)
                            values.append(
                                (
                                    abs(along),
                                    np.linalg.norm(diff - along * axis),
                                    abs(g - h),
                                    g,
                                    h,
                                )
                            )
                names = (
                    "axial_mm",
                    "transverse_mm",
                    "gap_error_mm",
                    "candidate_gap_mm",
                    "target_gap_mm",
                )
                expected = 4 if label == "native_repeat" else 16
                if len(values) != expected:
                    raise ValueError("Missing paired seams")
                yield {
                    "rank": rank,
                    "method": label,
                    "failure": "",
                    "phase": phase,
                    **dict(zip(names, map(mean, zip(*values)), strict=True)),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "body", "fresh", "dataset", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(score(a.root, a.body, a.fresh, a.dataset))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
