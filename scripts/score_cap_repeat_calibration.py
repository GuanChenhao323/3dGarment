"""Calibrate projected sleeve fullness using a second simulation of each candidate action."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from estimate_cap_fullness_from_surface import (
    INTERIOR,
    candidate_fields,
    estimate,
    field,
    summarize,
    targets,
)
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from score_cap_local_surfaces import case_geometry


def calibrate(axis, left, right, observation):
    interval = float((right - left) @ axis)
    if interval <= 1e-9:
        return None
    return float(1 + 0.2 * np.clip(((observation - left) @ axis) / interval, 0, 1))


def score(a, gid, case, control):
    meshes, points, sites, _, _ = case_geometry(a, gid, case)
    bases = candidate_fields(meshes, points, sites)
    anchors = {}
    for j, (probes, first, last) in bases.items():
        other = ["repair" + str(1 - j), "keep" + str(1 - j)]
        if all(k in meshes for k in other):
            anchors[j] = [field(probes, meshes[k]) for k in other]
    rows = {}
    if a.interior:
        sid = gid.split("__")[-1]
        for amount in INTERIOR:
            for i in (0, 1):
                if not (
                    a.control
                    / "targets"
                    / sid
                    / f"{amount:.2f}"
                    / str(i)
                    / "result.json"
                ).is_file():
                    raise ValueError("Missing original target simulation")
    # Read verified original records. The source evaluator is never allowed to simulate a missing target.
    reuse = SimpleNamespace(**{**vars(a), "out": a.control})
    for ratio, i, mesh in targets(reuse, gid, meshes):
        if mesh is None:
            continue
        for j, (probes, first, last) in bases.items():
            key = f"{ratio:.2f}/{i}/{j}"
            obs = field(probes, mesh)
            raw = estimate(first, last, obs)
            if raw != control["predictions"].get(key):
                raise ValueError("Frozen field projection failed replay")
            if raw is None or j not in anchors:
                continue
            a0, a1 = anchors[j]
            axis = last - first
            rows[key] = {
                **raw,
                "calibrated": calibrate(axis, a0, a1, obs),
                "repeat_span_fraction": float(((a1 - a0) @ axis) / (axis @ axis)),
            }
    return {"id": gid, "predictions": rows}


def run(a):
    reg = read(a.control / "protocol.json")
    views = read(a.images / "summary.json")
    if (
        reg["images"] != digest(a.images / "summary.json")
        or reg["config"] != digest(a.config)
        or reg["texture"] != digest(a.texture)
    ):
        raise ValueError("Changed observations or solver inputs")
    a.interior = bool(reg["ratios"])
    a.infer_joins = True
    ids = reg["cases"]
    if a.interior and reg["ratios"] != list(INTERIOR):
        raise ValueError("Different continuous target tasks")
    if not a.prepare_only and read(a.control / "summary.json")["garments"] != len(ids):
        raise ValueError("Incomplete original field experiment")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "control": digest(a.control / "protocol.json"),
            "fields": digest(
                Path(__file__).with_name("estimate_cap_fullness_from_surface.py")
            ),
            "policy": "same probes, opposite-repeat endpoint calibration, reject nonpositive ordering, clip to 1.00--1.20",
        },
    )
    if a.prepare_only:
        return
    cases = []
    for gid in ids:
        name = gid.split("__")[-1] + ".json"
        f = a.out / name
        if not f.exists():
            original = read(a.control / name)
            if original["id"] != gid:
                raise ValueError("Different frozen garment")
            record_json(f, score(a, gid, views[gid], original))
        row = read(f)
        if row["id"] != gid:
            raise ValueError("Different saved garment")
        cases.append(row)
    methods = ("projected", "nearest", "midpoint", "calibrated")
    sums = {"garments": len(ids), "endpoints": summarize(cases, (1.0, 1.2), methods)}
    if a.interior:
        sums["interior"] = summarize(cases, INTERIOR, methods)
        sums["per_ratio"] = {str(r): summarize(cases, [r], methods) for r in INTERIOR}
    record_json(a.out / "summary.json", sums)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "images",
        "references",
        "candidates",
        "control",
        "dataset",
        "config",
        "texture",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
