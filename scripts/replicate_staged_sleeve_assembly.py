"""Repeat the staged and equal-duration direct controls on the next eligible registered garment."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from continue_equal_length_cap_in_stages import run as stage
from drape_adaptive_sleeve_handoff import curves
from edit_matched_cap_intents import read
from follow_equal_caps_through_length_edit import simulate
from grade_staged_cap_observations import run as grade
from localize_sleeve_damage import digest
from prepare_released_cap_restart import prepare
from register_paired_sleeve_bodies import load_yaml


def run(a):
    drapes = a.drapes
    reg = read(drapes / "protocol.json")
    initial_screen = read(a.previous / "reference_screen.json")
    current_screen = read(drapes / "reference_screen.json")
    if (
        initial_screen != current_screen
        or reg["rank"] != sorted(current_screen["clean"])[1]
        or digest(a.body) != reg["body"]
    ):
        raise ValueError("Independent garment or anatomy selection failed")
    cfg = drapes / "release_config.yaml"
    res = load_yaml(cfg)["sim"]["config"]["resolution_scale"]
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    if digest(sim) != reg["simulator"] or digest(cfg) != reg["config"]:
        raise ValueError("Different native simulator or configuration")
    a.out.mkdir(exist_ok=True, parents=True)
    spec = {}
    for name in ("source", "alternative"):
        (sp,) = (drapes / name).glob("*_specification.json")
        if digest(sp) != reg["cuts"][name]:
            raise ValueError("Changed cut")
        spec[name] = sp
    _, quality = curves(
        spec["source"],
        0,
        SimpleNamespace(
            system=a.system, config=cfg, texture=a.texture, out=a.out, resolution=res
        ),
        sim,
        False,
    )
    if quality is None:
        raise ValueError("Cannot register native layout")
    common = a.out / "released"
    if not common.exists():
        prepare(
            a.data,
            a.roster,
            drapes,
            common,
            remesh_body=a.body if a.allow_retriangulation else None,
        )
    (pose,) = common.glob("*_sim.obj")
    (chart,) = common.glob("*_specification.json")
    (box,) = common.glob("*_boxmesh.obj")
    stamp = read(common / "metrics.json")
    if digest(pose) != stamp["restart_mesh"] or stamp["published_contacts"] != 0:
        raise ValueError("Changed released initial state")
    for name, folder in (
        ("source", "release"),
        ("alternative", "paired_cuts/alternative"),
    ):
        d = a.out / folder
        d.parent.mkdir(parents=True, exist_ok=True)
        simulate(a, d, spec[name], pose, chart, box, sim, cfg)
    stages = a.out / "stages"
    stage(
        SimpleNamespace(
            drapes=drapes,
            restarts=a.out,
            system=a.system,
            texture=a.texture,
            out=stages,
            prepare_only=False,
        )
    )
    grade(
        SimpleNamespace(
            drapes=drapes,
            stages=stages,
            body=a.body,
            output=stages / "observations.csv",
            unfold=True,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "roster",
        "previous",
        "drapes",
        "body",
        "system",
        "texture",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--allow-retriangulation", action="store_true")
    run(p.parse_args())
