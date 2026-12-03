"""Repeat the aligned curved-seam pilot under finer triangular discretization."""

import argparse
from pathlib import Path

import numpy as np
from drape_printed_sleeve_pilot import sample
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_printed_sleeve_pilot import score
from test_curved_sleeve_basting import assemble
from test_shared_sleeve_reach_families import save

from sewable.pipeline.xpbd import XPBDConfig, simulate


def run(a):
    coarse = read(a.coarse / "protocol.json")
    if (
        coarse["method"] != "aligned3"
        or coarse["spacing"] != 8
        or coarse["config"] != digest(a.config)
    ):
        raise ValueError("Wrong coarse assembly")
    if coarse["assembly"] != digest(
        Path(__file__).with_name("test_curved_sleeve_basting.py")
    ):
        raise ValueError("Changed assembly")
    baseline = list(score(a.coarse))
    if len(baseline) != 16:
        raise ValueError("Incomplete primary baseline")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "spacing": 4,
            "coarse": digest(a.coarse / "protocol.json"),
            "config": coarse["config"],
            "method": "aligned3",
            "code": digest(Path(__file__)),
            "mesh": digest(Path(__file__).with_name("drape_printed_sleeve_pilot.py")),
        },
    )
    protocol = digest(a.out / "protocol.json")
    cfg = XPBDConfig.from_yaml(
        str(a.config), fabric="cotton", backend="warp", device="cpu", record_every=10000
    )
    for seed in (0, 1):
        for length in (200, 220, 240, 264):
            dest = a.out / f"cap{length}_start{seed}.json"
            if dest.exists():
                if read(dest)["protocol"] != protocol:
                    raise ValueError("Incompatible solve")
                continue
            mesh, pins, hem = sample(length, seed, 4)
            original = mesh.x[pins].copy()
            assemble(mesh, length, "flat3" if length == 200 else "aligned3")
            result = simulate(mesh, None, cfg, pinned=pins.tolist())
            if (
                not np.isfinite(result.final).all()
                or np.max(abs(result.final[pins] - original)) > 0.01
            ):
                raise ValueError("Failed to preserve fixed mounting")
            delta = result.final[hem] - result.final[pins[1]]
            record_json(
                dest,
                {
                    "protocol": protocol,
                    "length": length,
                    "seed": seed,
                    "vertices": len(mesh.x),
                    "faces": len(mesh.faces),
                    "drop_mm": float(-delta[1]),
                    "depth_mm": float(delta[2]),
                    "summary": result.summary(),
                },
            )
    rows = list(score(a.out))
    save(a.out / "paired.csv", rows)
    # Compare the two fine candidates directly against the opposite start of each coarse reference.
    for dst, src in zip(rows, baseline, strict=True):
        if any(
            dst[k] != src[k]
            for k in ("reference_cap", "test_cap", "test_start", "phase")
        ):
            raise ValueError("Different reference or action")
        for k in ("target_drop_mm", "target_depth_mm", "usable_reference"):
            dst[k] = src[k]
        dst["distance_mm"] = float(
            np.hypot(
                dst["target_drop_mm"] - dst["drop_mm"],
                dst["target_depth_mm"] - dst["depth_mm"],
            )
        )
    save(a.out / "coarse_reference.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "coarse", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
