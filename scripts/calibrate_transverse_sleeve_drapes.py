"""Predict intermediate fullness from within-panel distance calibrated on two candidate drapes."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from test_draped_underarm_tape import infer
from test_released_sleeve_area import mesh_from
from test_transverse_sleeve_histories import contour_grader, quarter_mark
from test_transverse_sleeve_tape import candidate_geodesics
from sewable.core.pattern import load_garmentcode


def observations(a, parent, gid, ratio, cfg, tmp, views=None, arm=None):
    sid = gid.split("__")[-1]
    src = parent / (sid + "_specification.json")
    mesh = mesh_from(src, tmp, sid, a.res)
    pat = load_garmentcode(read(src))
    stamp = {"id": gid}
    if views is None:
        stamp.update(
            ratio=ratio, spec=digest(src), config=cfg["config"], texture=cfg["texture"]
        )
    else:
        stamp.update(spec_sha256=digest(src), config_sha256=cfg["config"])
    for rep in (0, 1):
        meta = read(parent / str(rep) / "result.json")
        if any(
            meta["protocol"].get(k) != v for k, v in {**stamp, "repeat": rep}.items()
        ):
            raise ValueError("Mismatched cloth observation")
        if meta.get("failure"):
            yield None, None, {}, str(meta["failure"])
            continue
        cloth = meta["drape"]
        path = Path(cloth["final_mesh"])
        if path.name != sid + "_sim.obj" or (
            views is None
            and not path.resolve().is_relative_to((parent / str(rep)).resolve())
        ):
            raise ValueError("Unexpected simulation surface")
        if views is not None and digest(path) != views[arm + str(rep)]["mesh"]:
            raise ValueError("Candidate endpoint surface changed")
        mark = quarter_mark(mesh, pat, path, sid, True)
        yield mark["geo_flat"], mark["geo_surface"], cloth, mark["geo_missing"]


def design(a, gid, rank, cfg, views, tmp, longitudinal):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    outputs, _ = file_functions(a, gid)
    grade = contour_grader(outputs, gid, folder)
    flat, offsets = [], []
    for value, arm in ((1.0, "repair"), (1.2, "keep")):
        path = tmp / (arm + ".json")
        path.write_text(json.dumps(outputs(value)[0]))
        flat.append(candidate_geodesics(path, tmp / arm, sid, a.res, (0.25,))[0.25])
        parent = a.root / "candidates" / sid / arm
        observations_at_end = list(
            observations(a, parent, gid, value, cfg, tmp / (arm + "_drape"), views, arm)
        )
        changes = [
            d - f
            for f, d, _, _ in observations_at_end
            if d is not None and f is not None
        ]
        offsets.append(mean(changes) if len(changes) == 2 else None)
    corrected = [
        v + correction if v is not None and correction is not None else None
        for v, correction in zip(flat, offsets, strict=True)
    ]
    for truth in cfg["ratios"]:
        parent = a.fields / "targets" / sid / f"{truth:.2f}"
        for rep, (_, measured, cloth, missing) in enumerate(
            observations(a, parent, gid, truth, cfg, tmp / str(truth))
        ):
            rounded = (
                None if measured is None else 5 * int(np.floor(measured / 5 + 0.5))
            )
            for method, ends in (
                ("flat_width", flat),
                ("transport_width", corrected),
                ("transport_length", None),
            ):
                if ends is None:
                    baseline = longitudinal[(rank, truth, rep)]
                    pred = float(baseline["choice"]) if baseline["choice"] else None
                    reading = baseline["reading_mm"]
                    seam = baseline["selected"]
                    lo, hi = [baseline[seam + "_" + k + "_mm"] for k in ("low", "high")]
                else:
                    reading = rounded
                    lo, hi = ends
                    pred = infer(rounded, lo, hi)
                repair, edit = grade(pred, truth)
                yield dict(
                    rank=rank,
                    ratio=truth,
                    repeat=rep,
                    method=method,
                    low_mm=lo,
                    high_mm=hi,
                    measurement_mm=reading,
                    width_raw_mm=measured,
                    low_offset_mm=offsets[0],
                    high_offset_mm=offsets[1],
                    choice=pred,
                    repair=repair,
                    edit=edit,
                    joint=repair * edit,
                    supplied_joint=int(all(grade(truth, truth))),
                    midpoint_joint=int(all(grade(1.1, truth))),
                    self_contacts=cloth.get("self_collisions"),
                    body_contacts=cloth.get("body_collisions"),
                    static=int(cloth.get("static", False)),
                    width_missing=missing,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "dataset", "config", "texture", "longitudinal", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--cohort", required=True, choices=("original", "replication"))
    a = p.parse_args()
    a.references = a.root / "references"
    images = a.root / "images/summary.json"
    views = read(images)
    groups = [
        a.root / s for s in ("field_interior_replay", "midpoint_replication/fields")
    ]
    a.fields = groups[int(a.cohort == "replication")]
    configs = [read(d / "protocol.json") for d in groups]
    for cfg in configs:
        if (
            len(cfg["cases"]) != 4
            or cfg["ratios"] != [1.05, 1.1, 1.15]
            or [cfg[k] for k in ("config", "texture", "images")]
            != [digest(p) for p in (a.config, a.texture, images)]
        ):
            raise ValueError("Registered cohort or simulation changed")
    if set(configs[0]["cases"]) & set(configs[1]["cases"]):
        raise ValueError("Overlapping cohorts")
    cfg = configs[int(a.cohort == "replication")]
    a.res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    with a.longitudinal.open() as f:
        rows = {
            (int(r["design"]), float(r["ratio"]), int(r["repeat"])): r
            for r in csv.DictReader(f)
            if r["cohort"] == a.cohort
            and r["method"] == "transport"
            and float(r["ratio"]) in cfg["ratios"]
        }
    if len(rows) != 24:
        raise ValueError("Missing same-garment longitudinal control")
    collected = []
    for rank, gid in enumerate(cfg["cases"], 1):
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            collected.extend(
                design(a, gid, rank, cfg, views[gid]["renders"], Path(tmp), rows)
            )
    if len(collected) != 72:
        raise ValueError("Incomplete width evaluation")
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, collected[0])
        writer.writeheader()
        writer.writerows(collected)
