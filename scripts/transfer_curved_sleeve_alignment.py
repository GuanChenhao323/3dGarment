"""Compare aligned and preformed cap starts across the physical pilot's full paired roster."""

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
    prior = digest(a.prior / "protocol.json")
    base = read(a.prior / "protocol.json")
    flat = read(a.flat / "protocol.json")
    if (
        base["config"] != digest(a.config)
        or flat["prior"] != prior
        or flat["initial_gap_mm"] != 3
        or base["spacing"] != 8
    ):
        raise ValueError("Different controls or mesh")
    diagnostics = {220: a.small, 240: a.high / "cap240", 264: a.high / "cap264"}
    cfg = XPBDConfig.from_yaml(
        str(a.config), fabric="cotton", backend="warp", device="cpu", record_every=10000
    )
    for mode in ("aligned3", "wave3"):
        out = a.out / mode
        out.mkdir(exist_ok=True, parents=True)
        source = {}
        for length, folder in diagnostics.items():
            p = read(folder / "protocol.json")
            if (p["prior"], p["seed"], p["length"]) != (prior, 0, length):
                raise ValueError("Different registered start")
            src = folder / (mode + ".json")
            if read(src)["protocol"] != digest(folder / "protocol.json"):
                raise ValueError("Preexisting outcome or pose changed")
            source[length] = src
        record_json(
            out / "protocol.json",
            {
                "prior": prior,
                "flat": digest(a.flat / "protocol.json"),
                "inputs": {str(k): digest(f) for k, f in source.items()},
                "method": mode,
                "spacing": 8,
                "config": base["config"],
                "code": digest(Path(__file__)),
                "assembly": digest(
                    Path(__file__).with_name("test_curved_sleeve_basting.py")
                ),
                "primary": "aligned3; wave3 controls added precurvature, three gathered second starts held out",
            },
        )
        signature = digest(out / "protocol.json")
        for seed in (0, 1):
            for length in (200, 220, 240, 264):
                dest = out / f"cap{length}_start{seed}.json"
                if dest.exists():
                    if read(dest)["protocol"] != signature:
                        raise ValueError("Wrong cached solve")
                    continue
                if length == 200 or seed == 0:
                    if length == 200:
                        raw = read(a.flat / f"cap200_start{seed}.json")
                        if (raw["protocol"], raw["length"], raw["seed"]) != (
                            digest(a.flat / "protocol.json"),
                            200,
                            seed,
                        ):
                            raise ValueError("Changed common plain control")
                    else:
                        raw = read(source[length])
                    row = {k: raw[k] for k in ("drop_mm", "depth_mm", "summary")}
                else:
                    mesh, pins, hem = sample(length, seed, 8)
                    ref = read(a.prior / f"cap{length}_start{seed}.json")
                    if (ref["protocol"], ref["vertices"], ref["faces"]) != (
                        prior,
                        len(mesh.x),
                        len(mesh.faces),
                    ):
                        raise ValueError("Wrong mesh for held-out start")
                    previous = mesh.x[pins].copy()
                    assemble(mesh, length, mode)
                    result = simulate(mesh, None, cfg, pinned=pins.tolist())
                    if (
                        not np.isfinite(result.final).all()
                        or np.max(abs(result.final[pins] - previous)) > 0.01
                    ):
                        raise ValueError("Invalid final support")
                    d = result.final[hem] - result.final[pins[1]]
                    row = {
                        "drop_mm": float(-d[1]),
                        "depth_mm": float(d[2]),
                        "summary": result.summary(),
                    }
                record_json(
                    dest, {"protocol": signature, "length": length, "seed": seed, **row}
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "prior", "flat", "small", "high", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
