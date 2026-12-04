"""Carry the same received sleeve through two source-specific repairs and a 20 mm length edit."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from audit_published_hem_body_contacts import inspect, native_avatar
from continue_equal_length_cap_in_stages import registered_link
from drape_published_length_feedback import hems
from drape_transverse_sleeve_repair import read_seams, read_tracks
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from sleeve_curve_witness import encode
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save
from test_sleeve_curve_witness import front_caps, recover

from sewable.core.pattern import load_garmentcode

NAMES = (
    "source",
    "alternative",
    "common_receipt",
    "restored_source",
    "restored_alternative",
)


def table(path, rows):
    with TemporaryDirectory(dir=path.parent) as td:
        q = Path(td) / path.name
        save(q, rows)
        q.replace(path)


def simulate(a, directory, cut, start, chart, box, sim, config):
    directory.mkdir(exist_ok=True)
    inputs = directory / "input"
    inputs.mkdir(exist_ok=True)
    for p in (chart, box, start):
        registered_link(inputs / p.name, p)
    registered = inputs / start.name
    record_json(
        directory / "inputs.json",
        {
            k: digest(p)
            for k, p in {
                "cut": cut,
                "start": start,
                "chart": chart,
                "box": box,
                "sim": sim,
                "config": config,
            }.items()
        },
    )
    report = directory / "drape.json"
    if not report.exists():
        with (directory / "solver.log").open("a") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(sim),
                    "--cpu",
                    "--spec",
                    str(cut),
                    "--out",
                    str(directory),
                    "--source-drape",
                    str(registered),
                    "--continue-drape",
                    "--config",
                    str(config),
                    "--texture",
                    str(a.texture),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                cwd=a.system,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    q = read(report)
    mesh = Path(q["final_mesh"])
    if not (
        q["continued"]
        and q["source_drape_sha256"] == digest(start)
        and q["source_spec_sha256"] == digest(chart)
        and mesh.resolve().is_relative_to(directory.resolve())
    ):
        raise ValueError("Different solver inputs or output")
    return q, mesh


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    meta = read(a.drapes / "protocol.json")
    stage = read(a.stages / "protocol.json")
    with (a.stages / "observations.csv").open() as stream:
        (half,) = [r for r in csv.DictReader(stream) if r["method"] == "half"]
    if (
        half["verified_clean"] != "1"
        or stage["cold_registry"] != digest(a.drapes / "protocol.json")
        or digest(a.body) != meta["body"]
    ):
        raise ValueError("Registered clean common pose required")
    common = Path(read(a.stages / "half/drape.json")["final_mesh"])
    charts = a.stages / "half/input"
    (chart,) = charts.glob("*_specification.json")
    (box,) = charts.glob("*_boxmesh.obj")
    initial = read(a.stages / "half/inputs.json")
    config = a.drapes / "release_config.yaml"
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    if (
        digest(common) != read(a.stages / "half/metrics.json")["mesh"]
        or digest(chart) != initial["chart"]
        or digest(box) != initial["box"]
        or digest(config) != meta["config"]
        or digest(sim) != meta["simulator"]
    ):
        raise ValueError("Changed starting pose, material indexing or simulator")
    refdoc = read(chart)
    original = Path(read(a.drapes / "source/0/drape.json")["final_mesh"])
    arm = (
        10
        * load_yaml(
            original.with_name(
                original.name.replace("_sim.obj", "_body_measurements.yaml")
            )
        )["body"]["arm_length"]
    )
    cuts = {n: a.drapes / n / chart.name for n in NAMES}
    if any(digest(p) != meta["cuts"][n] for n, p in cuts.items()):
        raise ValueError("Changed archived cut")
    docs = {n: read(p) for n, p in cuts.items()}
    for n in ("source", "alternative"):
        pat = load_garmentcode(docs[n])
        roles = front_caps(pat, arm)
        packets = {
            s: encode("two_marks", frame.coordinates(pat.edge(k)), frame.chord)
            for s, (k, frame) in roles.items()
        }
        if (
            recover(docs["common_receipt"], arm, "two_marks", packets)
            != docs["restored_" + n]
        ):
            raise ValueError("Archived decoder output cannot be reproduced")
    edits = {}
    actual = {}
    for n, doc in docs.items():
        reach = measurements(load_garmentcode(doc), arm)["right_sleeve_f"][0]
        edits[n] = lengthen(doc, arm, reach + 20, "fraction")
        actual[n] = (
            measurements(load_garmentcode(edits[n]), arm)["right_sleeve_f"][0] - reach
        )
        if abs(actual[n] - 20) > 1e-5:
            raise ValueError("Requested material edit was not executed")
        path = a.out / n
        path.mkdir(exist_ok=True)
        record_json(path / chart.name, edits[n])
    record_json(
        a.out / "protocol.json",
        {
            "registry": digest(a.drapes / "protocol.json"),
            "stages": digest(a.stages / "protocol.json"),
            "verified_pose": digest(a.stages / "observations.csv"),
            "initial": digest(common),
            "sim": digest(sim),
            "config": digest(config),
            "schema": digest(Path(__file__)),
            "edit_mm": 20,
            "edited": {n: digest(a.out / n / chart.name) for n in NAMES},
        },
    )
    raw = []
    for n in NAMES:
        for h in ("source", "alternative"):
            for step, designs in (("repair", docs), ("edit", edits)):
                g = score(designs[n], load_garmentcode(designs[h]))
                raw.append(
                    dict(
                        method=n,
                        target=h,
                        step=step,
                        requested_mm=20,
                        actual_edit_mm=actual[n],
                        **g,
                    )
                )
    table(a.out / "flat.csv", raw)
    if a.prepare_only:
        return
    body, fb, oriented = native_avatar(a.body)
    res = load_yaml(config)["sim"]["config"]["resolution_scale"]
    _, ff = igl.read_triangle_mesh(str(box))
    curves = {}
    metrics = {}
    for step in ("repair", "edit"):
        for n in NAMES:
            d = a.out / n / step
            start = (
                common
                if step == "repair"
                else Path(read(a.out / n / "repair/drape.json")["final_mesh"])
            )
            cut = cuts[n] if step == "repair" else a.out / n / chart.name
            q, mesh = simulate(a, d, cut, start, chart, box, sim, config)
            v, f = igl.read_triangle_mesh(str(mesh))
            if not np.array_equal(f, ff):
                raise ValueError("Changed material faces")
            labels = (
                mesh.with_name(mesh.stem + "_segmentation.txt").read_text().splitlines()
            )
            bc, _ = inspect(v, f, labels, body, fb, oriented)
            cc = intersections(v, f)["triangle_pairs"]
            clean = int(
                q["static"]
                and not (
                    q["body_collisions"]
                    or q["self_collisions"]
                    or cc
                    or bc["avatar_pairs"]
                    or bc["inside_vertices"]
                )
            )
            metrics[step, n] = dict(
                method=n,
                step=step,
                clean=clean,
                cloth_pairs=cc,
                solver_self=q["self_collisions"],
                solver_body=q["body_collisions"],
                static=int(q["static"]),
                **bc,
            )
            table(a.out / "quality.csv", list(metrics.values()))
            with TemporaryDirectory(dir=d) as tmp:
                w = Path(tmp)
                probe = w / mesh.name
                probe.symlink_to(mesh)
                (w / box.name).symlink_to(box.resolve())
                curves[step, n] = (
                    read_seams(refdoc, probe, res, w),
                    read_tracks(refdoc, probe, res, w, hems(refdoc, arm)),
                )
            rows = []
            for (stage_id, method), ts in curves.items():
                for history in ("source", "alternative"):
                    if (stage_id, history) not in curves:
                        continue
                    target = curves[stage_id, history]
                    errors = {}
                    for key, got, wanted in zip(
                        ("cap_mm", "hem_mm"), ts, target, strict=True
                    ):
                        if got.keys() != wanted.keys() or len(got) != 4:
                            raise ValueError("Lost sleeve curves")
                        errors[key] = np.mean(
                            [curve_distance(got[k], wanted[k]) for k in wanted]
                        )
                    rows.append(
                        dict(
                            step=stage_id,
                            method=method,
                            target=history,
                            valid_pair=metrics[stage_id, method]["clean"]
                            * metrics[stage_id, history]["clean"],
                            **errors,
                        )
                    )
            table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("drapes", "stages", "body", "system", "texture", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
