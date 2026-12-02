"""Compare native CPU drapes of the actual plain repair, unchanged gather and intended sleeve."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assemble_transverse_sleeve_decisions import specification_key
from drape_transverse_sleeve_repair import read_seams
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from receive_sleeve_width import receive
from resolve_plain_sleeve_reach import table
from score_released_routed_seams import curve_distance


def compare(a):
    a.output.mkdir(parents=True, exist_ok=True)
    reg = read(a.queued / "protocol.json")
    cfg = read(a.root / "midpoint_replication/fields/protocol.json")
    gid = reg["id"]
    if reg["rank"] != 2 or cfg["cases"][1] != gid:
        raise ValueError("Different contact-free design")
    for path, k in (
        (a.config, "solver"),
        (a.texture, "texture"),
        (a.decisions, "decisions"),
        (a.system / "system.json", "system"),
    ):
        if digest(path) != reg[k]:
            raise ValueError("Mismatch in queued study: " + k)
    sid = gid.split("__")[-1]
    name = sid + "_specification.json"
    original = a.queued / name
    if digest(original) != reg["cut"]:
        raise ValueError("Existing repair changed")
    targets = {
        arm: a.root / "references" / sid / arm / name for arm in ("plain", "gather")
    }
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    import warp

    warp_bin = Path(warp.__file__).resolve().parent / "bin"
    protocol = dict(
        warp_core=digest(warp_bin / "warp.so"),
        cpu_compiler=digest(warp_bin / "warp-clang.so"),
        queued=digest(a.queued / "protocol.json"),
        code=digest(Path(__file__)),
        native=digest(sim),
        specs={k: digest(p) for k, p in targets.items()},
        backend="cpu",
        repeats=2,
    )
    record_json(a.output / "protocol.json", protocol)
    obs = [
        r
        for r in table(a.decisions)
        if r["rank"] == "2"
        and r["truth"] == "1.0"
        and r["repeat"] == "0"
        and r["source"] == "geo_surface"
        and r["decoder"] == "binary"
    ]
    if len(obs) != 1:
        raise ValueError("Missing plain reference observation")
    folder = a.dataset.joinpath(*gid.split("__"))
    arm_mm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    with TemporaryDirectory(dir=a.output) as tmp:
        emitted = Path(tmp) / name
        choice = receive(
            targets["gather"], emitted, arm_mm, float(obs[0]["measured_mm"]), a.config
        )
        if choice["choice"] != 1.0:
            raise ValueError("Receiver no longer selects repair")
        cut = read(emitted)
    actual = a.output / name
    record_json(actual, cut)
    record_json(
        a.output / "receiver.json",
        dict(
            spec=digest(actual),
            matches_queued=specification_key(cut) == specification_key(read(original)),
        ),
    )
    targets["executed"] = actual
    res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]

    def curves(spec, path):
        with TemporaryDirectory(dir=a.output) as tmp:
            return read_seams(read(spec), Path(path), res, Path(tmp))

    def error(first, second):
        return float(np.mean([curve_distance(first[k], second[k]) for k in first]))

    gpu = []
    identity = read(a.root / "images/summary.json")[gid]["renders"]
    for i in (0, 1):
        meta = read(targets["plain"].parent / str(i) / "result.json")
        path = Path(meta["drape"]["final_mesh"])
        if (
            meta["protocol"]["spec_sha256"] != digest(targets["plain"])
            or digest(path) != identity["plain" + str(i)]["mesh"]
        ):
            raise ValueError("Different GPU baseline")
        gpu.append(curves(targets["plain"], path))
    cpu = {}
    rows = []
    for arm in ("plain", "gather", "executed"):
        for repeat in (0, 1):
            dest = a.output / arm / str(repeat)
            dest.mkdir(parents=True, exist_ok=True)
            result = dest / "drape.json"
            if not result.exists():
                cmd = [
                    sys.executable,
                    "-u",
                    str(sim),
                    "--cpu",
                    "--spec",
                    str(targets[arm]),
                    "--out",
                    str(dest),
                    "--config",
                    str(a.config),
                    "--texture",
                    str(a.texture),
                ]
                with (dest / "solver.log").open("a") as log:
                    proc = subprocess.run(
                        cmd,
                        cwd=a.system,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                if proc.returncode:
                    record_json(dest / "failure.json", dict(returncode=proc.returncode))
                    raise RuntimeError(
                        f"Native CPU solve failed at {arm}, repeat {repeat}"
                    )
            drape = read(result)
            if drape.get("backend") != "cpu":
                raise ValueError("Unexpected backend")
            cpu[arm, repeat] = curves(targets[arm], drape["final_mesh"])
            row = {
                k: drape[k]
                for k in (
                    "static",
                    "self_collisions",
                    "body_collisions",
                    "frame",
                    "elapsed_s",
                )
            }
            row.update(
                arm=arm,
                repeat=repeat,
                opposite_gpu_plain_mm=error(cpu[arm, repeat], gpu[1 - repeat]),
            )
            record_json(dest / "registered.json", row)
            rows.append(row)
            if a.pilot and arm == "plain" and repeat == 0:
                return
    for row in rows:
        arm, i = row["arm"], row["repeat"]
        row["opposite_cpu_plain_mm"] = error(cpu[arm, i], cpu["plain", 1 - i])
    record_json(a.output / "summary.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "dataset",
        "config",
        "texture",
        "system",
        "decisions",
        "queued",
        "output",
    ):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--pilot",
        action="store_true",
        help="Stop after registering the first plain CPU drape to the independent GPU reference",
    )
    compare(p.parse_args())
