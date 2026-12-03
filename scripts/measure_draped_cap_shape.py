"""Compare the same front sleeve traces before and after removal of rigid cap motion."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from test_shared_sleeve_reach_families import save

FRONT = ("right_sleeve_f", "left_sleeve_f")
BACK = ("right_sleeve_b", "left_sleeve_b")


def stations(x):
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    keep = np.r_[True, np.diff(along) > 0]
    along, x = along[keep], x[keep]
    if along[-1] <= 0:
        raise ValueError("Degenerate cap trace")
    u = np.linspace(0, along[-1], 65)
    return np.column_stack([np.interp(u, along, xyz) for xyz in x.T])


def fit(x, y):
    cx, cy = x.mean(axis=0), y.mean(axis=0)
    u, _, vt = np.linalg.svd((x - cx).T @ (y - cy))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rot = u @ vt
    return rot, cy - cx @ rot


def measure(tr, ref):
    a = {k: stations(tr[k]) for k in FRONT + BACK}
    b = {k: stations(ref[k]) for k in FRONT + BACK}
    # Preserve anatomical side and the native directed seam. Fit on backs only.
    rb, tb = fit(np.vstack([a[k] for k in BACK]), np.vstack([b[k] for k in BACK]))
    world = []
    back = []
    shape = []
    intrinsic = []
    for k in FRONT:
        rot, t = fit(a[k], b[k])
        world.append(curve_distance(tr[k], ref[k]))
        back.append(curve_distance(tr[k] @ rb + tb, ref[k]))
        shape.append(curve_distance(tr[k] @ rot + t, ref[k]))
        da = np.linalg.norm(a[k][:, None] - a[k][None, :], axis=2)
        db = np.linalg.norm(b[k][:, None] - b[k][None, :], axis=2)
        intrinsic.append(abs(da - db).max() / 2)
    return {
        "world_mm": np.mean(world),
        "back_fit_mm": np.mean(back),
        "per_front_fit_mm": np.mean(shape),
        "arc_fraction_station_lower_mm": max(intrinsic),
    }


def run(drapes, out):
    proto = read(drapes / "protocol.json")
    config = drapes / "release_config.yaml"
    if digest(config) != proto["config"]:
        raise ValueError("Changed simulation config")
    ctx = SimpleNamespace(
        out=drapes, resolution=load_yaml(config)["sim"]["config"]["resolution_scale"]
    )
    states = {}
    for m, sha in proto["cuts"].items():
        (p,) = (drapes / m).glob("*_specification.json")
        if digest(p) != sha:
            raise ValueError("Changed cut")
        for start in (0, 1):
            states[m, start] = curves(p, start, ctx, None, True)
    rows = []
    for (m, start), (tr, q) in states.items():
        for anchor in ("source", "alternative"):
            ref, rq = states[anchor, 1 - start]
            rows.append(
                dict(
                    method=m,
                    start=start,
                    reference=anchor,
                    clean_pair=int(clean(q) and clean(rq)),
                    **measure(tr, ref),
                )
            )
    save(out, rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("drapes", type=Path)
    a.add_argument("out", type=Path)
    p = a.parse_args()
    run(p.drapes, p.out)
