"""Evaluate finer mark quantization on either registered source history with matched initialization."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from audit_published_hem_body_contacts import inspect, native_avatar
from drape_published_length_feedback import hems
from drape_transverse_sleeve_repair import read_seams, read_tracks
from edit_matched_cap_intents import read
from follow_equal_caps_through_length_edit import simulate, table
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from sleeve_curve_witness import MARKS
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_paired_release_grading import score
from test_sleeve_curve_witness import front_caps, recover

from sewable.core.pattern import load_garmentcode


def marks(doc, arm):
    p = load_garmentcode(doc)
    return {
        s: MARKS @ fr.coordinates(p.edge(key))[:, 1]
        for s, (key, fr) in front_caps(p, arm).items()
    }


def tracks(mesh, box, chart, res, arm, folder):
    with TemporaryDirectory(dir=folder) as tmp:
        w = Path(tmp)
        probe = w / mesh.name
        probe.symlink_to(mesh)
        (w / box.name).symlink_to(box.resolve())
        return read_seams(chart, probe, res, w), read_tracks(
            chart, probe, res, w, hems(chart, arm)
        )


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    p = read(a.follow / "protocol.json")
    meta = read(a.drapes / "protocol.json")
    if (
        digest(a.drapes / "protocol.json") != p["registry"]
        or digest(a.body) != meta["body"]
    ):
        raise ValueError("Changed enrolled case")
    history = a.history
    restored = "restored_" + history
    seed = a.follow / history / "repair/input"
    (chart,) = seed.glob("*_specification.json")
    (box,) = seed.glob("*_boxmesh.obj")
    (initial,) = seed.glob("*_sim.obj")
    cfg = a.drapes / "release_config.yaml"
    res = load_yaml(cfg)["sim"]["config"]["resolution_scale"]
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    if (
        digest(initial) != p["initial"]
        or digest(cfg) != p["config"]
        or digest(sim) != p["sim"]
    ):
        raise ValueError("Changed initialization")
    docs = {}
    for name in (history, restored, "common_receipt"):
        f = a.drapes / name / chart.name
        if digest(f) != meta["cuts"][name]:
            raise ValueError("Changed cut")
        docs[name] = read(f)
    source = docs[history]
    orig = Path(read(a.drapes / "source/0/drape.json")["final_mesh"])
    arm = (
        10
        * load_yaml(
            orig.with_name(orig.name.replace("_sim.obj", "_body_measurements.yaml"))
        )["body"]["arm_length"]
    )
    charts = read(chart)
    values = marks(source, arm)
    truth = read(a.follow / history / chart.name)
    if digest(a.follow / history / chart.name) != p["edited"][history]:
        raise ValueError("Changed edited target")
    record_json(
        a.out / "protocol.json",
        {
            "follow": digest(a.follow / "protocol.json"),
            "body": digest(a.body),
            "ticks_mm": [1, 0.5, 0.25],
            "width_per_mark": 16,
            "history": history,
            "initial": digest(initial),
            "script": digest(Path(__file__)),
        },
    )
    evaluated = {}
    flat = []
    rows = []
    avatar, bf, oriented = native_avatar(a.body)
    if not oriented:
        raise ValueError("Oriented watertight avatar required")
    _, faces = igl.read_triangle_mesh(str(box))
    if not a.prepare_only:
        with (a.follow / "quality.csv").open() as f:
            refs = {r["step"]: r for r in csv.DictReader(f) if r["method"] == history}
        if set(refs) != {"repair", "edit"}:
            raise ValueError("Missing independently graded target states")
    for tick in (1, 0.5, 0.25):
        base = a.out / ("tick_" + str(tick))
        base.mkdir(exist_ok=True)
        ints = {s: np.rint(y / tick).astype(int) for s, y in values.items()}
        if any(np.abs(x).max() > 32767 for x in ints.values()):
            raise ValueError("Record overflow")
        decoded = recover(
            docs["common_receipt"],
            arm,
            "two_marks",
            {s: q * tick for s, q in ints.items()},
        )
        if tick == 1 and decoded != docs[restored]:
            raise ValueError("Failed baseline replay")
        check = marks(decoded, arm)
        if any(
            not np.array_equal(np.rint(y / tick), ints[s]) for s, y in check.items()
        ):
            raise ValueError("Re-encoding changed the record")
        reach = measurements(load_garmentcode(decoded), arm)["right_sleeve_f"][0]
        edited = lengthen(decoded, arm, reach + 20, "fraction")
        if (
            abs(
                measurements(load_garmentcode(edited), arm)["right_sleeve_f"][0]
                - reach
                - 20
            )
            > 1e-5
        ):
            raise ValueError("Edit failed")
        start = initial
        valid_path = True
        for step, doc, target in (("repair", decoded, source), ("edit", edited, truth)):
            d = base / step
            d.mkdir(exist_ok=True)
            spec = d / chart.name
            record_json(spec, doc)
            g = score(doc, load_garmentcode(target))
            flat.append(
                {
                    "tick_mm": tick,
                    "step": step,
                    "flat_full": g["full"],
                    "contour_mm": g["sleeve_mm"],
                    "max_mark_error_mm": max(
                        np.max(abs(check[s] - values[s])) for s in check
                    ),
                    "max_absolute_code": max(np.max(abs(i)) for i in ints.values()),
                }
            )
            if a.prepare_only:
                continue
            key = (digest(spec), digest(start))
            reused = key in evaluated
            if reused:
                q, mesh = evaluated[key]
            elif tick == 1:
                q = read(a.follow / restored / step / "drape.json")
                if q["source_drape_sha256"] != digest(start):
                    raise ValueError("Incorrect baseline start")
                mesh = Path(q["final_mesh"])
            else:
                q, mesh = simulate(a, d / "drape", spec, start, chart, box, sim, cfg)
            evaluated[key] = q, mesh
            start = mesh
            v, f = igl.read_triangle_mesh(str(mesh))
            if not np.array_equal(f, faces):
                raise ValueError("Material indexing changed")
            labels = (
                mesh.with_name(mesh.stem + "_segmentation.txt").read_text().splitlines()
            )
            cloth = intersections(v, f, labels)
            body, _ = inspect(v, f, labels, avatar, bf, oriented)
            clean = int(
                q["static"]
                and not (
                    q["self_collisions"]
                    or q["body_collisions"]
                    or cloth["triangle_pairs"]
                    or body["avatar_pairs"]
                    or body["inside_vertices"]
                )
            )
            ref = Path(read(a.follow / history / step / "drape.json")["final_mesh"])
            got = tracks(mesh, box, charts, res, arm, d)
            want = tracks(ref, box, charts, res, arm, d)
            distances = {}
            for key, xx, yy in zip(("cap_mm", "hem_mm"), got, want, strict=True):
                if xx.keys() != yy.keys() or len(xx) != 4:
                    raise ValueError("Missing trace")
                distances[key] = np.mean([curve_distance(xx[k], yy[k]) for k in xx])
            valid_pair = clean * int(refs[step]["clean"])
            valid_path &= bool(valid_pair)
            rows.append(
                dict(
                    **flat[-1],
                    reused_identical_cut_and_pose=int(reused),
                    step_valid=clean,
                    reference_valid=int(refs[step]["clean"]),
                    valid_pair=valid_pair,
                    all_stages_valid=int(valid_path),
                    static=int(q["static"]),
                    cloth_pairs=cloth["triangle_pairs"],
                    solver_self=q["self_collisions"],
                    solver_body=q["body_collisions"],
                    avatar_pairs=body["avatar_pairs"],
                    inside_vertices=body["inside_vertices"],
                    **distances,
                )
            )
            table(a.out / "scores.csv", rows)
    table(a.out / "flat.csv", flat)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("drapes", "follow", "body", "system", "texture", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--history", choices=("source", "alternative"), default="alternative"
    )
    run(p.parse_args())
