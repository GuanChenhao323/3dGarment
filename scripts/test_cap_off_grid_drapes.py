"""Blind continuous sleeve estimates on two between-menu targets and independent drapes."""

import argparse
import csv
from functools import lru_cache, partial
from pathlib import Path

from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import (
    candidate_fields,
    field,
    native_spec,
    registered_spec,
)
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from run_paired_drape import compute
from score_cap_local_surfaces import case_geometry
from score_continuous_fullness_edits import editing_functions, grade_tasks
from test_cap_ratio_library import (
    continuous_repeat_choices,
    generated_choices,
    midpoint_mesh,
    prototypes,
)


def run(a):
    a.fields = a.root / "midpoint_replication/fields"
    a.executable_midpoints = a.root / "midpoint_replication/executable"
    a.references, a.candidates = a.root / "references", a.root / "candidates"
    protocol = read(a.fields / "protocol.json")
    roster = a.root / "images/summary.json"
    ratios = (1.075, 1.125)
    if any(
        digest(p) != protocol[k]
        for k, p in (("config", a.config), ("texture", a.texture), ("images", roster))
    ):
        raise ValueError("Changed field protocol")
    views = read(roster)
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cases": protocol["cases"][:2],
            "ratios": list(ratios),
            "starts": 2,
            "configuration": digest(a.config),
            "system": digest(a.system_dir / "system.json"),
            "texture": digest(a.texture),
            "scorer": digest(Path(__file__)),
            "selection": "first two of the second cohort in frozen order",
            "choices": digest(Path(__file__).with_name("test_cap_ratio_library.py")),
        },
    )
    for design, gid in enumerate(protocol["cases"][:2], 1):
        sid = gid.split("__")[-1]
        source = a.dataset.joinpath(*gid.split("__"))
        if not a.prepare_only:
            meshes, points, sites, _, _ = case_geometry(a, gid, views[gid])
            execute, target, _ = editing_functions(a, gid)
            grade = lru_cache(None)(partial(grade_tasks, execute, target))
            bases = {
                i: (q, lo, field(q, midpoint_mesh(a, gid, execute, i)), hi)
                for i, (q, lo, hi) in candidate_fields(meshes, points, sites).items()
            }
            if len(bases) != 2:
                raise ValueError("Missing independent repeat")
            paired = {}
            for i, (q, lo, mid, hi) in bases.items():
                j = 1 - i
                paired[i] = (
                    prototypes(lo, mid, hi),
                    prototypes(
                        field(q, meshes[f"repair{j}"]),
                        field(q, midpoint_mesh(a, gid, execute, j)),
                        field(q, meshes[f"keep{j}"]),
                    ),
                )
        for ratio in ratios:
            folder = a.out / sid / f"{ratio:.3f}"
            folder.mkdir(parents=True, exist_ok=True)
            cut = folder / (sid + "_specification.json")
            registered_spec(cut, native_spec(gid, source, ratio), create=True)
            if a.prepare_only:
                continue
            for repeat in range(2):
                run_dir = folder / str(repeat)
                output = run_dir / "result.json"
                stamp = {
                    "cut": digest(cut),
                    "config": digest(a.config),
                    "texture": digest(a.texture),
                    "repeat": repeat,
                }
                if not output.exists():
                    record_json(
                        output, {"protocol": stamp, **compute(cut, None, run_dir, a)}
                    )
                result = read(output)
                if result["protocol"] != stamp:
                    raise ValueError("Changed target simulation")
                mesh = (
                    None
                    if result.get("failure")
                    else read_surface(Path(result["drape"]["final_mesh"]), 10)
                )
                methods = (
                    "two",
                    "three",
                    "five_linear",
                    "five_piecewise",
                    "continuous_linear",
                    "continuous_piecewise",
                    "continuous_linear_mean",
                    "continuous_linear_cross",
                    "continuous_piecewise_mean",
                    "continuous_piecewise_cross",
                )
                for library, (q, lo, mid, hi) in bases.items():
                    if mesh is None:
                        choices = [(m, None) for m in methods]
                    else:
                        x = field(q, mesh)
                        choices = list(generated_choices(x, lo, mid, hi))
                        choices.extend(continuous_repeat_choices(x, *paired[library]))
                    for method, choice in [*choices, ("supplied", ratio)]:
                        score = grade(choice, ratio)
                        yield {
                            "design": design,
                            "ratio": ratio,
                            "repeat": repeat,
                            "library": library,
                            "method": method,
                            "choice": choice,
                            "joint": int(score["joint"]),
                            "failure": result.get("failure", ""),
                        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "config", "texture", "system_dir", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.idle_card = args.infer_joins = True
    rows = list(run(args))
    if not args.prepare_only:
        if len(rows) != 176:
            raise ValueError("Incomplete off-grid evaluation")
        with (args.out / "scores.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, rows[0])
            writer.writeheader()
            writer.writerows(rows)
