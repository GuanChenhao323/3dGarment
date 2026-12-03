"""Change only the initial layer spacing in eight matched curved-seam drapes."""

import argparse
from pathlib import Path

import numpy as np
from drape_printed_sleeve_pilot import sample
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_curved_sleeve_basting import assemble

from sewable.pipeline.xpbd import XPBDConfig, simulate


def run(a):
    base = read(a.prior / "protocol.json")
    study = read(a.diagnosis / "protocol.json")
    if (
        base["config"] != digest(a.config)
        or base["spacing"] != 8
        or study["prior"] != digest(a.prior / "protocol.json")
    ):
        raise ValueError("Changed pilot or diagnosis")
    single = read(a.diagnosis / "flat3.json")
    if (
        single["protocol"] != digest(a.diagnosis / "protocol.json")
        or single["mode"] != "flat3"
        or (study["length"], study["seed"]) != (220, 0)
    ):
        raise ValueError("Unregistered exploratory condition")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "prior": study["prior"],
            "diagnosis": digest(a.diagnosis / "flat3.json"),
            "config": base["config"],
            "code": digest(Path(__file__)),
            "assembly": digest(
                Path(__file__).with_name("test_curved_sleeve_basting.py")
            ),
            "mesh": digest(Path(__file__).with_name("drape_printed_sleeve_pilot.py")),
            "spacing": 8,
            "initial_gap_mm": 3,
            "fit_case": [220, 0],
            "other_runs": 7,
        },
    )
    stamp = digest(a.out / "protocol.json")
    cfg = XPBDConfig.from_yaml(
        str(a.config), fabric="cotton", backend="warp", device="cpu", record_every=10000
    )
    for seed in (0, 1):
        for length in (200, 220, 240, 264):
            dest = a.out / f"cap{length}_start{seed}.json"
            if dest.exists():
                if read(dest)["protocol"] != stamp:
                    raise ValueError("Changed gap confirmation")
                continue
            control = read(a.prior / f"cap{length}_start{seed}.json")
            mesh, pins, hem = sample(length, seed, 8.0)
            if (
                control["protocol"] != study["prior"]
                or control["vertices"] != len(mesh.x)
                or control["faces"] != len(mesh.faces)
            ):
                raise ValueError("Different mesh or initial study")
            if (length, seed) == (220, 0):
                row = {k: single[k] for k in ("drop_mm", "depth_mm", "summary")}
            else:
                old = mesh.x.copy()
                assemble(mesh, length, "flat3")
                if not np.allclose(mesh.x[:, :2], old[:, :2]) or not np.allclose(
                    mesh.x[:, 2] - old[:, 2],
                    np.where(mesh.vertex_panel == 1, -17.0, 0.0),
                ):
                    raise ValueError("Change exceeded the initial layer spacing")
                res = simulate(mesh, None, cfg, pinned=pins.tolist())
                if (
                    not np.isfinite(res.final).all()
                    or np.max(abs(res.final[pins] - old[pins])) > 0.01
                ):
                    raise ValueError("Invalid support after solve")
                delta = res.final[hem] - res.final[pins[1]]
                row = {
                    "drop_mm": float(-delta[1]),
                    "depth_mm": float(delta[2]),
                    "summary": res.summary(),
                }
            record_json(
                dest, {"protocol": stamp, "seed": seed, "length": length, **row}
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "prior", "diagnosis", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
