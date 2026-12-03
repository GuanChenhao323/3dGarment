"""On the plain mounted coupon vary only XPBD projections per substep at each resolution."""

import argparse
from pathlib import Path

import numpy as np
from bound_curved_sleeve_extension import lower_bound
from drape_printed_sleeve_pilot import sample
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_printed_sleeve_pilot import quality
from test_curved_sleeve_basting import assemble
from test_shared_sleeve_reach_families import save

from sewable.pipeline.xpbd import XPBDConfig, simulate


def triangle_stretch(mesh, positions):
    p = mesh.rest_2d[mesh.faces]
    q = positions[mesh.faces]
    rest = np.stack((p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=2)
    now = np.stack((q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=2)
    strain = np.linalg.svd(now @ np.linalg.inv(rest), compute_uv=False)[:, 0] - 1
    area = abs(np.linalg.det(rest))
    ix = np.argsort(strain)
    weights = np.cumsum(area[ix]) / area.sum()
    return float(strain[ix[np.searchsorted(weights, 0.95)]]), float(strain.max())


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = {
        k: digest(p / "protocol.json")
        for k, p in (("coarse", a.coarse), ("fine", a.fine))
    }
    stamp.update(
        code=digest(Path(__file__)),
        config=digest(a.config),
        iterations=[1, 4, 16],
        length=200,
        seed=0,
        wall_seconds=1800,
    )
    if read(a.fine / "protocol.json")["coarse"] != stamp["coarse"] or any(
        read(p / "protocol.json")["config"] != stamp["config"]
        for p in (a.coarse, a.fine)
    ):
        raise ValueError("Different cloth or mounting")
    record_json(a.out / "protocol.json", stamp)
    sig = digest(a.out / "protocol.json")
    rows = []
    for iters in (1, 4, 16):
        for spacing, folder in ((8, a.coarse), (4, a.fine)):
            dest = a.out / f"spacing{spacing}_iter{iters}.json"
            if not dest.exists():
                cfg = XPBDConfig.from_yaml(
                    str(a.config),
                    fabric="cotton",
                    backend="warp",
                    device="cpu",
                    record_every=10000,
                )
                if cfg.iterations != 1 or cfg.substeps != 10:
                    raise ValueError("Unexpected numerical baseline")
                cfg.iterations = iters
                cfg.time_cap_s = stamp["wall_seconds"]
                mesh, pins, hem = sample(200, 0, spacing)
                fixed = mesh.x[pins].copy()
                assemble(mesh, 200, "flat3")
                res = simulate(mesh, None, cfg, pinned=pins.tolist())
                if (
                    not np.isfinite(res.final).all()
                    or np.max(abs(res.final[pins] - fixed)) > 0.01
                ):
                    raise ValueError("Invalid fixed mount")
                summary = res.summary()
                d = res.final[hem] - res.final[pins[1]]
                drop, depth = float(-d[1]), float(d[2])
                if iters == 1:
                    ref = read(folder / "cap200_start0.json")
                    if max(
                        abs(ref["drop_mm"] - drop), abs(ref["depth_mm"] - depth)
                    ) > 0.01 or quality(ref) != quality({"summary": summary}):
                        raise ValueError("Prior baseline failed replay")
                _, _, extension = lower_bound(
                    200, drop, depth, summary["seam_alignment_max_mm"]
                )
                p95, peak = triangle_stretch(mesh, res.final)
                record_json(
                    dest,
                    {
                        "protocol": sig,
                        "values": {
                            "mesh_mm": spacing,
                            "iterations": iters,
                            "drop_mm": drop,
                            "depth_mm": depth,
                            "extension_lower_bound": extension,
                            "area95_principal_extension": p95,
                            "max_principal_extension": peak,
                            "static_frame": summary["static_frame"],
                            "frames": summary["frames_simulated"],
                            "gap_mm": summary["seam_alignment_max_mm"],
                            "crossings": summary["penetration"][
                                "self_intersecting_edges"
                            ],
                            "geometric_quality": quality({"summary": summary}),
                        },
                    },
                )
            data = read(dest)
            if data["protocol"] != sig:
                raise ValueError("Different convergence test")
            rows.append(data["values"])
            save(a.out / "progress.csv", rows)
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "coarse", "fine", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
