"""Separate rigid placement from shape error on accepted native sleeve-cap tracks."""

import argparse
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table


def sample(points, n):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    pts = points[np.r_[True, lengths > 0]]
    if len(pts) < 2:
        raise ValueError("Degenerate seam")
    arc = np.r_[0.0, np.cumsum(lengths[lengths > 0])]
    return np.column_stack(
        [np.interp(np.linspace(0, arc[-1], n), arc, c) for c in pts.T]
    )


def compare(candidate, target, n):
    # Orient each named front/back pair by least discrepancy in the common body frame.
    xx, yy = [], []
    for a, b in zip(candidate, target, strict=True):
        x, y = sample(a, n), sample(b, n)
        if np.sum((x[::-1] - y) ** 2) < np.sum((x - y) ** 2):
            x = x[::-1]
        xx.append(x)
        yy.append(y)
    x, y = np.concatenate(xx), np.concatenate(yy)
    w = np.tile(np.r_[0.5, np.ones(n - 2), 0.5], len(xx))
    w /= w.sum()
    dx, dy = x - w @ x, y - w @ y
    u, _, vt = np.linalg.svd((w[:, None] * dx).T @ dy)
    rot = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt

    def rms(delta):
        return float(np.sqrt(w @ (delta**2).sum(axis=1)))

    raw, centered, aligned = rms(x - y), rms(dx - dy), rms(dx @ rot - dy)
    if not aligned <= centered + 1e-8 or not centered <= raw + 1e-8:
        raise ValueError("Rigid fit increased discrepancy")
    return raw, centered, aligned


def run(a):
    registered = {r["cut"]: r for r in table(a.assembly / "assemblies.csv")}
    args = SimpleNamespace(
        out=a.assembly,
        resolution=load_yaml(a.assembly / "release_config.yaml")["sim"]["config"][
            "resolution_scale"
        ],
    )

    @cache
    def tracks(cut):
        row = registered[cut]
        if not (
            row["valid"] == row["completed"] == "1"
            and all(
                row[k] == "0"
                for k in ("cloth_pairs", "avatar_pairs", "inside_vertices")
            )
        ):
            raise ValueError("Contact-invalid assembly")
        (spec,) = (a.assembly / "cuts" / cut).glob("*_specification.json")
        track, quality = curves(spec, 0, args, None, True)
        if not clean(quality):
            raise ValueError("Failed native settling criterion")
        return track

    rows = []
    for r in table(a.assembly / "scores.csv"):
        if r["valid_pair"] != "1":
            continue
        cand, truth = tracks(r["cut"]), tracks(r["reference"])
        for side in ("left", "right"):
            names = sorted(k for k in truth if k.startswith(side + "_"))
            if len(names) != 2:
                raise ValueError("Lost cap front/back pair")
            x, y = [cand[k] for k in names], [truth[k] for k in names]
            distance = np.mean(
                [curve_distance(i, j) for i, j in zip(x, y, strict=True)]
            )
            if abs(distance - float(r[side + "_cap_mm"])) > 1e-6:
                raise ValueError(
                    "Could not reproduce archived body-frame cap distances"
                )
            for n in (51, 101, 201):
                raw, centered, aligned = compare(x, y, n)
                rows.append(
                    {
                        k: r[k]
                        for k in (
                            "rank",
                            "changed",
                            "step",
                            "method",
                            "cut",
                            "reference",
                        )
                    }
                    | {
                        "side": side,
                        "points_per_track": n,
                        "raw_mm": raw,
                        "translation_aligned_mm": centered,
                        "rigid_aligned_mm": aligned,
                        "original_curve_distance_mm": distance,
                    }
                )
    if not rows:
        raise ValueError("No approved candidate-reference pair")
    atomic_table(a.output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembly", type=Path)
    p.add_argument("output", type=Path)
    run(p.parse_args())
