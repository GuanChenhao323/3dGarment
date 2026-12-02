"""Replay the original cold starts and drape three placement-only corrections."""

import argparse
from pathlib import Path

import warp
import yaml
from drape_indistinguishable_sleeves import errors, solve, tracks
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def run(a):
    baseline = read(a.prior / "final.json")
    original = read(a.prior / "protocol.json")
    update = read(a.placement / "protocol.json")
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    cfg = a.prior / "matched.yaml"
    cpu = read(a.cpu / "protocol.json")
    lib = Path(warp.__file__).resolve().parent / "bin"
    files = [
        (a.prior / "protocol.json", update["prior"]),
        (cfg, original["cfg"]),
        (a.cpu / "protocol.json", original["cpu"]),
        (sim, cpu["native"]),
        (lib / "warp.so", cpu["warp_core"]),
        (lib / "warp-clang.so", cpu["cpu_compiler"]),
        (a.texture, original["texture"]),
        (a.system / "system.json", original["system"]),
    ]
    case = read(a.study / "registration.json")["cases"][9]
    folder = a.dataset.joinpath(*case["gid"].split("__"))
    sid = folder.name
    body = folder / (sid + "_body_measurements.yaml")
    files += [
        (body, original["body"]),
        (a.study / "registration.json", original["reg"]),
    ]
    if (
        any(digest(p) != expected for p, expected in files)
        or update["primary"] != "follow_XYZ"
    ):
        raise ValueError("Prior settings or registered placement changed")
    arm = 10 * yaml.safe_load(body.read_text())["body"]["arm_length"]
    res = yaml.safe_load(cfg.read_text())["sim"]["config"]["resolution_scale"]
    filename = sid + "_specification.json"
    targets = {}
    quality = {}
    for h in (52, 60):
        k = f"native{h}"
        path = a.prior / k / filename
        if digest(path) != original["cuts"][k]:
            raise ValueError("Changed target")
        knots = tracks(path, arm, res, a.placement)
        for i in (0, 1):
            dest = path.parent / str(i)
            if (
                not (dest / "drape.json").is_file()
                or digest(Path(read(dest / "drape.json")["final_mesh"]))
                != read(dest / "quality.json")["sha256"]
            ):
                raise ValueError("Missing or changed prior target solve")
            targets[h, i], quality[h, i] = solve(a, k, i, path, sim, cfg, knots, sid)
    rows = []
    for action in ("none", "bit52", "bit60"):
        k = action + "_follow_XYZ"
        path = a.placement / k / filename
        if digest(path) != update["cuts"][k]:
            raise ValueError("Changed re-anchored geometry")
        knots = tracks(path, arm, res, a.placement)
        for i in (0, 1):
            curves, stats = solve(a, k, i, path, sim, cfg, knots, sid)
            for h in (52, 60):
                prior = next(
                    r
                    for r in baseline
                    if (r["reference"], r["repeat"], r["action"]) == (h, i, action)
                )
                result = errors(curves, targets[h, 1 - i])
                rows.append(
                    dict(
                        reference=h,
                        repeat=i,
                        action=action,
                        placement=update["primary"],
                        inherited={p: prior[p] for p in result},
                        adjusted=result,
                        quality=stats,
                        inherited_quality=prior["quality"],
                        reference_quality=quality[h, 1 - i],
                    )
                )
    record_json(a.placement / "final.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "placement", "dataset", "study", "texture", "system", "cpu"):
        parser.add_argument(key, type=lambda x: Path(x).resolve())
    run(parser.parse_args())
