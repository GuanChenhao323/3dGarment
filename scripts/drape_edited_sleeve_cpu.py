"""Follow both decisions on the registered clean sleeve through a further fullness edit and CPU drape."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from drape_transverse_sleeve_repair import read_seams
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from resolve_plain_sleeve_reach import bounds_score
from score_released_routed_seams import curve_distance
from sewable.core.pattern import load_garmentcode


def run(a):
    import warp

    prior = read(a.previous / "protocol.json")
    pilot = read(a.queued / "protocol.json")
    gid = pilot["id"]
    sid = gid.split("__")[-1]
    cohort = read(a.root / "midpoint_replication/fields/protocol.json")
    if (
        pilot["rank"] != 2
        or cohort["cases"][1] != gid
        or digest(a.queued / "protocol.json") != prior["queued"]
    ):
        raise ValueError("Different original two-history garment")
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    lib = Path(warp.__file__).resolve().parent / "bin"
    if any(
        digest(p) != v
        for p, v in (
            (sim, prior["native"]),
            (lib / "warp.so", prior["warp_core"]),
            (lib / "warp-clang.so", prior["cpu_compiler"]),
            (a.config, pilot["solver"]),
            (a.texture, pilot["texture"]),
            (a.system / "system.json", pilot["system"]),
        )
    ):
        raise ValueError("Different native backend or physics")
    a.output.mkdir(exist_ok=True, parents=True)
    name = sid + "_specification.json"
    folder = a.dataset.joinpath(*gid.split("__"))
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    received = a.root / "references" / sid / "gather" / name
    corrected = a.previous / name
    rec = read(a.previous / "receiver.json")
    if (
        digest(received) != prior["specs"]["gather"]
        or digest(corrected) != rec["spec"]
        or not rec["matches_queued"]
    ):
        raise ValueError("Different previously evaluated repair")
    paths = {}
    for key in ("plain_target", "after_repair", "after_keep", "gather_target"):
        dest = a.output / key
        dest.mkdir(exist_ok=True)
        path = dest / name
        if key in ("after_repair", "after_keep"):
            with TemporaryDirectory(dir=dest) as tmp:
                new = Path(tmp) / name
                edit_file(
                    corrected if key == "after_repair" else received, new, arm, 1.1
                )
                registered_spec(path, read(new), create=True)
        else:
            ratio = 1.1 if key == "plain_target" else 1.2 * 1.1
            source = native_spec(gid, folder, ratio)
            if key == "plain_target":
                source = registered_spec(
                    a.root
                    / "midpoint_replication/fields/targets"
                    / sid
                    / "1.10"
                    / name,
                    source,
                )
            registered_spec(path, source, create=True)
        paths[key] = path
    pairs = {}
    for action in ("after_repair", "after_keep"):
        for truth in ("plain_target", "gather_target"):
            s = bounds_score(read(paths[action]), load_garmentcode(read(paths[truth])))
            pairs[action + "/" + truth] = dict(
                contour_upper_mm=float(s[0]),
                cap_error_mm=float(s[1]),
                lost_joins=int(s[2]),
                passed=int(s[3]),
            )
    record_json(a.output / "cad.json", pairs)
    record_json(
        a.output / "protocol.json",
        dict(
            previous=digest(a.previous / "protocol.json"),
            receiver=digest(a.previous / "receiver.json"),
            inputs={k: digest(p) for k, p in paths.items()},
            code=digest(Path(__file__)),
            native=prior["native"],
            config=digest(a.config),
            texture=digest(a.texture),
            warp_core=prior["warp_core"],
            cpu_compiler=prior["cpu_compiler"],
            multiplier=1.1,
            repeats=2,
            comparison="opposite cold start, four material cap seams in the body frame",
        ),
    )
    if a.prepare_only:
        return
    if len(read(a.previous / "summary.json")) != 6:
        raise ValueError("CPU repair control still incomplete")
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    curves = {}
    stats = {}
    for i in (0, 1):
        for k, src in paths.items():
            dest = src.parent / str(i)
            dest.mkdir(exist_ok=True)
            result = dest / "drape.json"
            if not result.exists():
                cmd = [
                    sys.executable,
                    "-u",
                    str(sim),
                    "--cpu",
                    "--spec",
                    str(src),
                    "--out",
                    str(dest),
                    "--config",
                    str(a.config),
                    "--texture",
                    str(a.texture),
                ]
                with (dest / "solver.log").open("a") as log:
                    ret = subprocess.run(
                        cmd,
                        cwd=a.system,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    ).returncode
                if ret:
                    record_json(dest / "failure.json", dict(returncode=ret))
                    raise RuntimeError(f"CPU simulation failed for {k}/{i}")
            data = read(result)
            mesh = Path(data["final_mesh"])
            if (
                data["backend"] != "cpu"
                or not data["independent_previous_frame"]
                or not mesh.resolve().is_relative_to(dest.resolve())
            ):
                raise ValueError("Different CPU output")
            with TemporaryDirectory(dir=dest) as tmp:
                curves[k, i] = read_seams(read(src), mesh, resolution, Path(tmp))
            stats[k, i] = {
                tag: data[tag]
                for tag in (
                    "frame",
                    "static",
                    "self_collisions",
                    "body_collisions",
                    "elapsed_s",
                )
            }
            record_json(
                dest / "registered.json", dict(**stats[k, i], mesh=digest(mesh))
            )
    rows = []
    for i in (0, 1):
        for truth in ("plain_target", "gather_target"):
            ref = curves[truth, 1 - i]
            for action in (truth, "after_repair", "after_keep"):
                errors = {
                    k: float(curve_distance(curves[action, i][k], v))
                    for k, v in ref.items()
                }
                rows.append(
                    dict(
                        truth=truth,
                        action=action,
                        repeat=i,
                        mean_mm=float(np.mean(list(errors.values()))),
                        seams_mm=errors,
                        status=stats[action, i],
                        reference_status=stats[truth, 1 - i],
                    )
                )
    record_json(a.output / "summary.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "dataset",
        "config",
        "texture",
        "system",
        "queued",
        "previous",
        "output",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
