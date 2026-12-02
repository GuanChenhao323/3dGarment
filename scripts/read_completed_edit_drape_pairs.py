"""Read completed opposite-start pairs without touching an active simulation."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import yaml
from drape_transverse_sleeve_repair import read_seams
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from score_released_routed_seams import curve_distance


def completed(root, config):
    proto = read(root / "protocol.json")
    if digest(config) != proto["config"] or proto["repeats"] != 2:
        raise ValueError("Different edit-drape protocol")
    res = yaml.safe_load(config.read_text())["sim"]["config"]["resolution_scale"]

    @lru_cache(None)
    def material(role, j):
        dest = root / role / str(j)
        meta = read(dest / "registered.json")
        data = read(dest / "drape.json")
        mesh = Path(data["final_mesh"])
        specs = list((root / role).glob("*_specification.json"))
        if (
            len(specs) != 1
            or digest(specs[0]) != proto["inputs"][role]
            or data["backend"] != "cpu"
            or not data["independent_previous_frame"]
            or digest(mesh) != meta["mesh"]
        ):
            raise ValueError("Different registered drape")
        with TemporaryDirectory(dir=root) as tmp:
            curves = read_seams(read(specs[0]), mesh, res, Path(tmp))
        return curves, meta

    for j in (0, 1):
        for target in ("plain_target", "gather_target"):
            for action in (target, "after_repair", "after_keep"):
                if not all(
                    (root / k / str(i) / "registered.json").is_file()
                    for k, i in ((target, 1 - j), (action, j))
                ):
                    continue
                ref, rs = material(target, 1 - j)
                curves, status = material(action, j)
                if curves.keys() != ref.keys() or len(ref) != 4:
                    raise ValueError("Lost a registered sleeve cap")
                dist = {k: float(curve_distance(curves[k], v)) for k, v in ref.items()}
                yield dict(
                    target=target,
                    action=action,
                    repeat=j,
                    mean_mm=fmean(dist.values()),
                    action_static=int(status["static"]),
                    ref_static=int(rs["static"]),
                    action_self=status["self_collisions"],
                    ref_self=rs["self_collisions"],
                    action_body=status["body_collisions"],
                    ref_body=rs["body_collisions"],
                    **dist,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "config", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    result = list(completed(a.root, a.config))
    if not result:
        raise ValueError("No completed opposite-start comparison")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)
