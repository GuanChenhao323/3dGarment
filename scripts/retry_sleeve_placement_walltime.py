"""Resume the registered four-design cloth experiment with a longer wall-clock allowance."""

import argparse
import subprocess
from pathlib import Path

import warp
import yaml
from drape_indistinguishable_sleeves import errors, solve, tracks
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def run(a):
    original = read(a.prior / "protocol.json")
    cpu = read(a.cpu / "protocol.json")
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    lib = Path(warp.__file__).resolve().parent / "bin"
    assets = (
        (a.cpu / "protocol.json", original["cpu"]),
        (a.texture, original["texture"]),
        (a.system / "system.json", original["system"]),
        (a.body, original["body"]),
        (a.study / "registration.json", original["cases"]),
        (sim, cpu["native"]),
        (lib / "warp.so", cpu["warp_core"]),
        (lib / "warp-clang.so", cpu["cpu_compiler"]),
    )
    if any(digest(p) != v for p, v in assets):
        raise ValueError("Changed registered inputs, build or system")
    timeout = a.prior / str(original["ranks"][0]) / "native/0/solver.log"
    if "SimTimeOutError" not in timeout.read_text(errors="replace")[-512:]:
        raise ValueError("Expected original native timeout")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "previous": digest(a.prior / "protocol.json"),
            "timeout": digest(timeout),
            "wall_seconds": 14400,
            "ranks": original["ranks"],
            "code": digest(Path(__file__)),
        },
    )
    cases = read(a.study / "registration.json")["cases"]
    arm = 10 * yaml.safe_load(a.body.read_text())["body"]["arm_length"]
    all_rows = []
    for rank in original["ranks"]:
        sid = cases[rank - 1]["gid"].split("__")[-1]
        old = a.prior / str(rank)
        prior = read(old / "protocol.json")
        original_cfg = old / "matched.yaml"
        if digest(original_cfg) != prior["config"]:
            raise ValueError("Registered physics changed")
        cfg = yaml.safe_load(original_cfg.read_text())
        cfg["sim"]["config"]["max_sim_time"] = 14400
        w = a.out / str(rank)
        w.mkdir(exist_ok=True)
        physics = w / "matched.yaml"
        if not physics.exists():
            with physics.open("x") as file:
                yaml.safe_dump(cfg, file)
        if yaml.safe_load(physics.read_text()) != cfg:
            raise ValueError("Only the wall-clock allowance may change")
        paths = {}
        knots = {}
        for kind, sha in prior["cuts"].items():
            original_cut = old / kind / (sid + "_specification.json")
            if digest(original_cut) != sha:
                raise ValueError("Registered cut changed")
            folder = w / kind
            folder.mkdir(exist_ok=True)
            path = folder / original_cut.name
            if not path.exists():
                path.symlink_to(original_cut.resolve())
            if path.resolve() != original_cut.resolve():
                raise ValueError("Different restart paper")
            paths[kind] = path
            knots[kind] = tracks(path, arm, cfg["sim"]["config"]["resolution_scale"], w)
        curves = {}
        quality = {}
        for start in (0, 1):
            for kind in ("native", "inherited", "follow"):
                failed = w / kind / str(start) / "failure.json"
                if failed.exists():
                    quality[kind, start] = read(failed)
                    continue
                try:
                    curves[kind, start], quality[kind, start] = solve(
                        a, kind, start, paths[kind], sim, physics, knots[kind], sid
                    )
                except subprocess.CalledProcessError as exc:
                    log = failed.parent / "solver.log"
                    if not log.is_file():
                        raise
                    failure = {
                        "failure": log.read_text(errors="replace")
                        .strip()
                        .splitlines()[-1][-240:],
                        "returncode": exc.returncode,
                        "solver_log": digest(log),
                    }
                    record_json(failed, failure)
                    quality[kind, start] = failure
        rows = []
        for i in (0, 1):
            for k in ("native", "inherited", "follow"):
                available = (k, i) in curves and ("native", 1 - i) in curves
                delta = (
                    errors(curves[k, i], curves["native", 1 - i]) if available else {}
                )
                rows.append(
                    {
                        "rank": rank,
                        "placement": k,
                        "repeat": i,
                        "available": available,
                        "quality": quality[k, i],
                        "target_quality": quality["native", 1 - i],
                        **delta,
                    }
                )
        record_json(w / "final.json", rows)
        all_rows.extend(rows)
    record_json(a.out / "final.json", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "study", "texture", "system", "cpu", "body", "out"):
        p.add_argument(key, type=lambda x: Path(x).resolve())
    run(p.parse_args())
