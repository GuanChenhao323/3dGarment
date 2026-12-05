"""Measure local plane-angle discrepancies on contact-clean paired sleeve drapes."""

import argparse
from functools import cache
from pathlib import Path

import igl
import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_exchange_sleeve_surfaces import patches
from summarize_cold_sleeve_routes import summarize
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table


def normals(v, f):
    tri = v[f]
    raw = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lens = np.linalg.norm(raw, axis=1)
    return raw / np.maximum(lens[:, None], 1e-15), lens > 1e-12


def directed(src, dst, side):
    angles, weights = [], []
    for half in ("f", "b"):
        panel = f"{side}_sleeve_{half}"
        vs, fs, points, w = src[panel]
        vt, ft, _, _ = dst[panel]
        sd, si, _ = igl.point_mesh_squared_distance(points, vs, fs)
        _, ti, _ = igl.point_mesh_squared_distance(points, vt, ft)
        if sd.max() > 1e-8:
            raise ValueError("Band quadrature point off source material")
        ns, valid_s = normals(vs, fs)
        nt, valid_t = normals(vt, ft)
        if not (valid_s[si].all() and valid_t[ti].all()):
            raise ValueError("Degenerate matched face")
        dot = np.abs(np.einsum("ij,ij->i", ns[si], nt[ti]))
        angles.append(np.degrees(np.arccos(np.clip(dot, 0, 1))))
        weights.append(w)
    x, w = np.concatenate(angles), np.concatenate(weights)
    return x, w / (2 * w.sum())


def angle_pair(a, b, side):
    x, p = directed(a, b, side)
    y, q = directed(b, a, side)
    values = np.r_[x, y]
    weights = np.r_[p, q]
    order = np.argsort(values)
    q90 = values[order[np.searchsorted(np.cumsum(weights[order]), 0.90)]]
    return float(np.dot(values, weights)), float(q90)


def run(a):
    folder = a.trial
    ledger = read(folder / "protocol.json")
    routes = folder / "routes.csv"
    if ledger["settings"] != digest(folder / "release_config.yaml") or ledger[
        "cut_routes"
    ] != digest(routes):
        raise ValueError("Different cuts or release settings")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "trial": digest(folder / "protocol.json"),
            "code": digest(Path(__file__)),
            "patches": digest(
                Path(__file__).with_name("score_exchange_sleeve_surfaces.py")
            ),
            "metric": "symmetric posed-area weighted unsigned tangent-plane angle, mean and pooled p90, nearest corresponding panel; no rigid alignment",
        },
    )
    scale = load_yaml(folder / "release_config.yaml")["sim"]["config"][
        "resolution_scale"
    ]

    @cache
    def get(cut):
        return patches(folder / "cuts" / cut, scale)

    completed = (
        {(r["method"], r["stage"]): r for r in summarize(folder)}
        if (folder / "scores.csv").exists()
        else {}
    )
    result = []
    for route in table(routes):
        entry = completed.get((route["method"], route["stage"]))
        row = {k: route[k] for k in ("rank", "method", "stage", "paper_mm")}
        row.update(
            status="pending",
            left_mean_deg=None,
            right_mean_deg=None,
            left_p90_deg=None,
            right_p90_deg=None,
        )
        if entry:
            if any(entry[k] != v for k, v in route.items()):
                raise ValueError("Registered route mismatch")
            row["status"] = "invalid"
            if entry["valid_reference"] == entry["valid_candidate"] == "1":
                a1, b = get(entry["cut"]), get(entry["reference"])
                row["status"] = "valid"
                for side in ("left", "right"):
                    row[side + "_mean_deg"], row[side + "_p90_deg"] = angle_pair(
                        a1, b, side
                    )
        result.append(row)
    atomic_table(a.out / "scores.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("out", type=Path)
    run(parser.parse_args())
