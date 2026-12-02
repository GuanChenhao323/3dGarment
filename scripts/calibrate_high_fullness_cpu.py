"""Measure whether a strong-gather simulation corrects extrapolation on the first registered release."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import warp
import yaml
from bound_pattern_contour_distance import contour_bounds
from compare_sleeve_width_profiles import SITES
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from prepare_recovered_drapes import record_json
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from test_full_range_sleeve_profile import extend, project
from test_released_sleeve_area import mesh_from
from test_three_sleeve_actions import measure
from test_transverse_sleeve_histories import draped_marks
from transfer_profile_to_released_drape import extended_profiles

ANCHORS = (1.0, 1.2, 2.0)


def prepare(a):
    a.fields = a.root / "field_interior_replay"
    a.references = a.root / "references"
    gid = read(a.fields / "protocol.json")["cases"][0]
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    if gid.split("__")[1] != "default_body" or read(a.fields / "protocol.json")[
        "config"
    ] != digest(a.config):
        raise ValueError("Expected the registered default-body control")
    conf = yaml.safe_load(a.config.read_text())
    release = simulation_settings(
        folder.parent / "dataset_properties_default_body.yaml"
    )
    conf["sim"]["config"]["material"]["garment_edge_ke"] = release["material"][
        "garment_edge_ke"
    ]
    if conf["sim"]["config"] != release:
        raise ValueError("Different release physics beyond bending")
    a.res = release["resolution_scale"]
    a.output.mkdir(parents=True, exist_ok=True)
    cfg = a.output / "matched.yaml"
    if not cfg.exists():
        with cfg.open("x") as f:
            yaml.safe_dump(conf, f)
    if yaml.safe_load(cfg.read_text()) != conf:
        raise ValueError("Stale simulation configuration")
    outputs, _ = file_functions(a, gid)
    cuts = {}
    for r in ANCHORS:
        dest = a.output / f"r{r:.2f}"
        dest.mkdir(exist_ok=True)
        path = dest / (sid + "_specification.json")
        registered_spec(path, outputs(r)[0], create=True)
        cuts[r] = path
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    binary = Path(warp.__file__).resolve().parent / "bin"
    prior = read(a.cpu_control / "protocol.json")
    if any(
        digest(p) != prior[k]
        for p, k in (
            (sim, "native"),
            (binary / "warp.so", "warp_core"),
            (binary / "warp-clang.so", "cpu_compiler"),
        )
    ):
        raise ValueError("Changed CPU backend")
    sources = [
        r
        for r in table(a.reports / "cap_profile_wide_original.csv")
        if r["rank"] == "1" and r["method"] == "wide_linear"
    ]
    if len(sources) != 1:
        raise ValueError("Missing registered target readings")
    reading = list(map(float, sources[0]["readings"].split("|")))
    with TemporaryDirectory(dir=a.output) as tmp:
        work = Path(tmp)
        bank = [
            r
            for r in table(a.reports / "cap_site_bank_original.csv")
            if r["rank"] == "1"
        ]
        nodes, nom, flat = extend(a, bank, outputs, work, gid)
        nodes, models = extended_profiles(nodes, flat, nom, outputs, work, gid, a.res)
    check = project(reading, nodes, models["wide_linear"])
    if check is None or abs(check - float(sources[0]["choice"])) > 1e-8:
        raise ValueError("Previously measured profile failed replay")
    record_json(
        a.output / "protocol.json",
        dict(
            id=gid,
            rank=1,
            body="mean_all",
            bending=release["material"]["garment_edge_ke"],
            config=digest(cfg),
            texture=digest(a.texture),
            system=digest(a.system / "system.json"),
            sim=digest(sim),
            cpu=digest(a.cpu_control / "protocol.json"),
            script=digest(Path(__file__)),
            cuts={str(r): digest(path) for r, path in cuts.items()},
            readings_mm=reading,
            nodes=list(nodes),
            flat=models["wide_flat"],
            repeats=2,
        ),
    )
    return gid, folder, outputs, cuts, cfg, sim, reading, nodes, models["wide_flat"]


def simulate(a, cut, j, cfg, sim, sid):
    dest = cut.parent / str(j)
    dest.mkdir(exist_ok=True)
    result = dest / "drape.json"
    if not result.exists():
        with (dest / "solver.log").open("a") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(sim),
                    "--cpu",
                    "--spec",
                    str(cut),
                    "--out",
                    str(dest),
                    "--config",
                    str(cfg),
                    "--texture",
                    str(a.texture),
                ],
                check=True,
                cwd=a.system,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    data = read(result)
    final = Path(data["final_mesh"])
    if (
        data["backend"] != "cpu"
        or not data["independent_previous_frame"]
        or not final.resolve().is_relative_to(dest.resolve())
    ):
        raise ValueError("Wrong cold-start result")
    with TemporaryDirectory(dir=dest) as tmp:
        mesh = mesh_from(cut, Path(tmp) / "box", sid, a.res)
        marks = draped_marks(mesh, load_garmentcode(read(cut)), final, sid, SITES, True)
    delta = [
        marks[s]["geo_surface"] - marks[s]["geo_flat"]
        if None not in (marks[s]["geo_surface"], marks[s]["geo_flat"])
        else None
        for s in SITES
    ]
    record_json(
        dest / "profile.json",
        dict(
            shift=delta,
            mesh=digest(final),
            frame=data["frame"],
            static=data["static"],
            self_collisions=data["self_collisions"],
            body_collisions=data["body_collisions"],
        ),
    )
    return delta


def run(a):
    gid, folder, outputs, cuts, cfg, sim, reading, nodes, flat = prepare(a)
    if a.prepare_only:
        return
    shifts = {r: [] for r in ANCHORS}
    for j in (0, 1):
        for r in ANCHORS:
            shifts[r].append(simulate(a, cuts[r], j, cfg, sim, folder.name))
    offsets = {
        r: [None if None in col else fmean(col) for col in zip(*v, strict=True)]
        for r, v in shifts.items()
    }
    truth = float(
        yaml.safe_load((folder / (folder.name + "_design_params.yaml")).read_text())[
            "design"
        ]["sleeve"]["connect_ruffle"]["v"]
    )
    targets = (
        load_garmentcode(read(folder / (folder.name + "_specification.json"))),
        load_garmentcode(native_spec(gid, folder, None, multiplier=1.1)),
    )
    scores = []
    for mode in ("two", "three"):
        refs = []
        for r, base in zip(nodes, flat, strict=True):
            lo, hi = (1.2, 2.0) if mode == "three" and r > 1.2 else (1.0, 1.2)
            t = (r - lo) / (hi - lo)
            refs.append(
                [
                    None if None in (u, v) else x + (1 - t) * u + t * v
                    for x, u, v in zip(base, offsets[lo], offsets[hi], strict=True)
                ]
            )
        choice = None if any(None in z for z in refs) else project(reading, nodes, refs)
        flags = (
            [0, 0]
            if choice is None
            else [
                int(
                    measure(s, tgt, 1)["cap_and_joins"]
                    and contour_bounds(load_garmentcode(s), tgt)["within"]
                )
                for s, tgt in zip(outputs(choice), targets, strict=True)
            ]
        )
        scores.append(
            dict(
                method=mode,
                truth=truth,
                choice=choice,
                repair=flags[0],
                edit=flags[1],
                joint=flags[0] * flags[1],
            )
        )
    record_json(a.output / "scores.json", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "dataset",
        "config",
        "texture",
        "system",
        "cpu_control",
        "reports",
        "output",
    ):
        p.add_argument(k, type=lambda s: Path(s).resolve())
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
