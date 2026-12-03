"""Replay the fine aligned cases stopped by the wall clock, extending only that limit."""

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


def replay(length, seed, cfg, old):
    mesh, pins, hem = sample(length, seed, 4)
    assemble(mesh, length, "flat3" if length == 200 else "aligned3")
    fixed = mesh.x[pins].copy()
    checked = []

    def verify(frame, x, info):
        if frame + 1 == old["summary"]["frames_simulated"]:
            delta = x[hem] - x[pins[1]]
            if (
                abs(-delta[1] - old["drop_mm"]) > 0.01
                or abs(delta[2] - old["depth_mm"]) > 0.01
            ):
                raise ValueError("Earlier wall-limited position did not replay")
            checked.append(frame)
        return False

    result = simulate(mesh, None, cfg, pinned=pins.tolist(), callback=verify)
    if (
        len(checked) != 1
        or not np.isfinite(result.final).all()
        or np.max(abs(result.final[pins] - fixed)) > 0.01
    ):
        raise ValueError("Missing earlier state or changed support")
    d = result.final[hem] - result.final[pins[1]]
    return {
        "drop_mm": float(-d[1]),
        "depth_mm": float(d[2]),
        "summary": result.summary(),
        "replayed_frame": checked[0],
    }


def run(a):
    old = read(a.fine / "protocol.json")
    if (old["spacing"], old["method"], old["config"]) != (
        4,
        "aligned3",
        digest(a.config),
    ):
        raise ValueError("Wrong fine study")
    cfg = XPBDConfig.from_yaml(
        str(a.config), fabric="cotton", backend="warp", device="cpu", record_every=10000
    )
    original = cfg.time_cap_s
    cfg.time_cap_s = 1800
    a.out.mkdir(parents=True, exist_ok=True)
    prior = digest(a.fine / "protocol.json")
    record_json(
        a.out / "protocol.json",
        {
            "parent": prior,
            "file": digest(Path(__file__)),
            "prior_limit": original,
            "limit": cfg.time_cap_s,
            "frames": cfg.frame_cap,
        },
    )
    sig = digest(a.out / "protocol.json")
    for seed in (0, 1):
        for length in (200, 220, 240, 264):
            src = a.fine / f"cap{length}_start{seed}.json"
            ref = read(src)
            if ref["protocol"] != prior:
                raise ValueError("Source unknown")
            out = a.out / src.name
            if out.exists():
                if read(out)["protocol"] != sig:
                    raise ValueError("Unexpected cached case")
                continue
            s = ref["summary"]
            timed = (
                s["static_frame"] is None
                and s["frames_simulated"] < cfg.frame_cap
                and s["runtime_s"] >= original
            )
            if timed != (length == 264):
                raise ValueError("Registered censored roster changed")
            row = (
                replay(length, seed, cfg, ref)
                if timed
                else {k: ref[k] for k in ("drop_mm", "depth_mm", "summary")}
            )
            record_json(
                out,
                {
                    "protocol": sig,
                    "source": digest(src),
                    "seed": seed,
                    "length": length,
                    **row,
                },
            )
    save(a.out / "paired.csv", list(score(a.out)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "fine", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
