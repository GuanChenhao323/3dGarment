"""Follow identical received papers and distinct source responses through native CPU draping."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from audit_sleeve_floor_information import ordered
from calibrate_full_sleeve_edges import ordered_curves
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from fit_whole_sleeve_opening import opening
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import bounds_score, table
from score_released_routed_seams import curve_distance, registered_curves
from sewable.core.pattern import load_garmentcode
from test_adaptive_plain_reach import bisect_range
from trace_draped_seams import read_obj
from transfer_sleeve_witnesses import cap_edges


def tracks(spec, arm, res, out):
    pat = load_garmentcode(read(spec))
    caps = list(cap_edges(canonical(pat)).values())
    torso = {t[0] for s, t in caps}
    roles = {}
    for (name, cap), _ in caps:
        panel = pat.panels[name]
        fit = opening(pat, name, torso, arm)

        def raw(i):
            return len(panel.edges) - 1 - i if panel.meta.get("reversed") else i

        cuff = [
            i
            for i, (a, b) in enumerate(panel.endpoints)
            if i not in fit["edges"]
            and np.allclose(panel.vertices[[a, b], 0], fit["hem_x"], rtol=0, atol=1e-5)
            and abs(panel.vertices[a, 1] - panel.vertices[b, 1]) > 1e-5
        ]
        if len(cuff) != 1:
            raise ValueError("Could not identify distal sleeve seam")
        roles["cap/" + name] = name, raw(cap)
        roles["distal/" + name] = name, raw(cuff[0])
    if len(roles) != 8:
        raise ValueError("Expected eight material edges")
    with TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / spec.name
        shutil.copyfile(spec, path)
        return ordered_curves(path, res, roles)


def errors(curves, targets):
    return {
        part: float(
            np.mean(
                [
                    curve_distance(a, targets[k])
                    for k, a in curves.items()
                    if k.startswith(part + "/")
                ]
            )
        )
        for part in ("distal", "cap")
    }


def prepare(a):
    import warp

    c = read(a.study / "registration.json")["cases"][9]
    if c["ordinal"] != 114 or c["gid"].split("__")[1] != "default_body":
        raise ValueError("Different witness garment")
    folder = a.dataset.joinpath(*c["gid"].split("__"))
    sid = folder.name
    q = c["truth"]
    design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    base = design["sleeve"]["length"]["v"]
    body_path = folder / (sid + "_body_measurements.yaml")
    body = yaml.safe_load(body_path.read_text())["body"]
    mean = yaml.safe_load(a.body.read_text())["body"]
    if (
        not all(body.get(k) == v for k, v in mean.items())
        or len(mean) < 20
        or a.body.stem != "mean_all"
    ):
        raise ValueError("Different default body measurements")
    arm = 10 * body["arm_length"]
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    lib = Path(warp.__file__).resolve().parent / "bin"
    cpu = read(a.cpu / "protocol.json")
    if any(
        digest(p) != cpu[k]
        for p, k in (
            (sim, "native"),
            (lib / "warp.so", "warp_core"),
            (lib / "warp-clang.so", "cpu_compiler"),
        )
    ):
        raise ValueError("Changed compiled CPU backend")
    release = simulation_settings(
        folder.parent / "dataset_properties_default_body.yaml"
    )
    cfg = yaml.safe_load(a.template.read_text())
    cfg["sim"]["config"] = release
    a.out.mkdir(exist_ok=True, parents=True)
    physics = a.out / "matched.yaml"
    if not physics.exists():
        with physics.open("x") as f:
            yaml.safe_dump(cfg, f)
    if yaml.safe_load(physics.read_text()) != cfg:
        raise ValueError("Changed physics")
    pts = {
        round(float(r["plain_mm"])): float(r["length"]) / base
        for r in table(a.study / "target_reach.csv")
        if r["policy"] == "no_query"
    }
    received = ordered(native_spec(c["gid"], folder, 1.2, length_multiplier=pts[52]))
    if received != ordered(
        native_spec(c["gid"], folder, 1.2, length_multiplier=pts[60])
    ):
        raise ValueError("Nonidentical source cuts")
    emitted = {}
    name = sid + "_specification.json"
    with TemporaryDirectory(dir=a.out) as td:
        work = Path(td)
        source = work / "input.json"
        source.write_text(json.dumps(received))
        plain = edit_file(
            source, work / "plain.json", arm, 1.0, absolute=True, program_bounds=True
        )
        interval = plain["right_sleeve_f"]["interval_mm"]
        for h in (52, 60):
            emitted["native" + str(h)] = ordered(
                native_spec(c["gid"], folder, q, length_multiplier=pts[h])
            )
            b, _ = bisect_range(interval, h, 1)
            dest = work / f"bit{h}.json"
            edit_file(
                source,
                dest,
                arm,
                q,
                absolute=True,
                program_bounds=True,
                plain_reach_range_mm=b,
            )
            emitted["bit" + str(h)] = ordered(read(dest))
        dest = work / "none.json"
        edit_file(source, dest, arm, q, absolute=True, program_bounds=True)
        emitted["none"] = ordered(read(dest))
    paths = {}
    for k, s in emitted.items():
        p = a.out / k / name
        p.parent.mkdir(exist_ok=True)
        registered_spec(p, s, create=True)
        paths[k] = p
    knots = {
        k: tracks(p, arm, release["resolution_scale"], a.out) for k, p in paths.items()
    }
    flat = []
    for h in (52, 60):
        ref = "native" + str(h)
        for k in ("native52", "native60", "none", "bit52", "bit60"):
            er, cap, lost, ok = bounds_score(
                read(paths[k]), load_garmentcode(read(paths[ref]))
            )
            flat.append(
                dict(
                    reference=h,
                    action=k,
                    repair_mm=er,
                    cap_mm=cap,
                    lost=lost,
                    passed=ok,
                    **errors(knots[k], knots[ref]),
                )
            )
    previous = table(a.study / "reach_bits.csv")
    for row in flat:
        h = row["reference"]
        if row["action"] not in ("none", f"bit{h}"):
            continue
        policy = "none" if row["action"] == "none" else "bisect_1"
        old = next(
            x
            for x in previous
            if round(float(x["plain_mm"])) == h and x["policy"] == policy
        )
        if abs(row["repair_mm"] - float(old["repair_mm"])) > 1e-6 or row[
            "passed"
        ] != int(old["repair"]):
            raise ValueError(
                "The prepared repair differs from the registered six-setting result"
            )
    record_json(a.out / "initial.json", flat)
    record_json(
        a.out / "protocol.json",
        dict(
            reg=digest(a.study / "registration.json"),
            controls=digest(a.study / "target_reach.csv"),
            code=digest(Path(__file__)),
            cuts={k: digest(p) for k, p in paths.items()},
            material=release["material"],
            cfg=digest(physics),
            texture=digest(a.texture),
            system=digest(a.system / "system.json"),
            cpu=digest(a.cpu / "protocol.json"),
            body_template=digest(a.body),
            body=digest(body_path),
            primary="four distal sleeve edges, equal-weight mean symmetric curve distance in body frame (mm)",
            secondary="four cap joins",
            starts=2,
        ),
    )
    return sim, physics, knots, paths, sid


def solve(a, k, i, path, sim, physics, knots, sid):
    dest = path.parent / str(i)
    dest.mkdir(exist_ok=True)
    report = dest / "drape.json"
    if not report.exists():
        with (dest / "solver.log").open("a") as f:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(sim),
                    "--cpu",
                    "--spec",
                    str(path),
                    "--out",
                    str(dest),
                    "--config",
                    str(physics),
                    "--texture",
                    str(a.texture),
                ],
                check=True,
                cwd=a.system,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    raw = read(report)
    mesh = Path(raw["final_mesh"])
    if (
        raw["backend"] != "cpu"
        or not raw["independent_previous_frame"]
        or not mesh.resolve().is_relative_to(dest.resolve())
    ):
        raise ValueError("Different cold-start drape")
    box, faces = read_obj(mesh.with_name(sid + "_boxmesh.obj"))
    xyz, ff = read_obj(mesh)
    if len(xyz) != len(box) or not np.array_equal(faces, ff):
        raise ValueError("Changed material connectivity")
    edges = {tuple(sorted(e)) for ij in ((0, 1), (1, 2), (2, 0)) for e in faces[:, ij]}
    curves, miss = registered_curves(box, xyz, edges, knots)
    if miss or len(curves) != 8:
        raise ValueError(f"Incomplete material tracking: {miss}")
    stats = {
        key: raw[key]
        for key in (
            "static",
            "self_collisions",
            "body_collisions",
            "frame",
            "moving_vertices",
        )
    }
    record_json(dest / "quality.json", dict(**stats, sha256=digest(mesh)))
    return curves, stats


def main(a):
    sim, physics, knots, paths, sid = prepare(a)
    if a.phase == "prepare":
        return
    curves = {}
    stats = {}
    for i in (0, 1):
        for k in ("native52", "native60", "none", "bit52", "bit60"):
            curves[k, i], stats[k, i] = solve(
                a, k, i, paths[k], sim, physics, knots[k], sid
            )
            if a.phase == "pilot":
                return
    result = []
    for i in (0, 1):
        for h in (52, 60):
            ref = "native" + str(h)
            for k in paths:
                result.append(
                    dict(
                        reference=h,
                        action=k,
                        repeat=i,
                        quality=stats[k, i],
                        reference_quality=stats[ref, 1 - i],
                        **errors(curves[k, i], curves[ref, 1 - i]),
                    )
                )
    record_json(a.out / "final.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "pilot", "run"))
    for k in (
        "dataset",
        "study",
        "template",
        "texture",
        "system",
        "cpu",
        "body",
        "out",
    ):
        p.add_argument(k, type=Path)
    main(p.parse_args())
