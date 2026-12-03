"""Test a coarse material-coordinate warm start against fine cold and preformed starts."""

import argparse
from pathlib import Path

import numpy as np
from drape_printed_sleeve_pilot import sample
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_printed_sleeve_pilot import quality
from test_curved_sleeve_basting import assemble, locate
from test_shared_sleeve_reach_families import save

from sewable.pipeline.xpbd import XPBDConfig, build_constraints, simulate


def transfer(coarse, final, fine):
    for k in (0, 1):
        faces = coarse.faces[coarse.face_panel == k]
        xy = coarse.rest_2d[faces]
        mat = np.stack((xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]), axis=2)
        inv = np.linalg.inv(mat)
        vertices = np.flatnonzero(fine.vertex_panel == k)
        for group in np.array_split(vertices, max(1, len(vertices) // 64)):
            query = fine.rest_2d[group]
            xy12 = np.einsum("fij,qfj->qfi", inv, query[:, None, :] - xy[None, :, 0, :])
            weights = np.concatenate(
                (1 - xy12.sum(axis=2, keepdims=True), xy12), axis=2
            )
            index = np.argmax(weights.min(axis=2), axis=1)
            bary = weights[np.arange(len(group)), index]
            at = np.einsum("qi,qij->qj", bary, xy[index])
            if bary.min() < -1e-7 or np.max(abs(at - query)) > 1e-6:
                raise ValueError("Fine mesh outside coarse material triangle")
            fine.x[group] = np.einsum("qi,qij->qj", bary, final[faces[index]])
    if np.max(abs(fine.x[fine.seam_pairs[0]] - final[coarse.seam_pairs[0]])) > 1e-5:
        raise ValueError("Material transfer changed sewn station")


def run(a):
    p = read(a.fine / "protocol.json")
    cref = digest(a.coarse / "protocol.json")
    if (p["spacing"], p["method"], p["coarse"], p["config"]) != (
        4,
        "aligned3",
        cref,
        digest(a.config),
    ):
        raise ValueError("Changed reference drapes")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "coarse": cref,
            "fine": digest(a.fine / "protocol.json"),
            "code": digest(Path(__file__)),
            "methods": [
                "flat-plane alignment at 4 mm",
                "wave3 at 4 mm",
                "8 mm aligned equilibrium projected to 4 mm",
            ],
        },
    )
    sig = digest(a.out / "protocol.json")
    cfg = XPBDConfig.from_yaml(
        str(a.config), fabric="cotton", backend="warp", device="cpu", record_every=10000
    )
    rows = []
    for seed in (0, 1):
        for length in (240, 264):
            dest = a.out / f"cap{length}_start{seed}.json"
            if not dest.exists():
                f = f"cap{length}_start{seed}.json"
                fine = read(a.fine / f)
                coarse = read(a.coarse / f)
                if (
                    fine["protocol"] != digest(a.fine / "protocol.json")
                    or coarse["protocol"] != cref
                    or not quality(coarse)
                ):
                    raise ValueError("Missing independent cold reference")
                cm, pin, hem = sample(length, seed, 8)
                assemble(cm, length, "aligned3")
                result = simulate(cm, None, cfg, pinned=pin.tolist())
                cd = result.final[hem] - result.final[pin[1]]
                if (
                    not quality({"summary": result.summary()})
                    or abs(-cd[1] - coarse["drop_mm"]) > 0.01
                    or abs(cd[2] - coarse["depth_mm"]) > 0.01
                ):
                    raise ValueError("Coarse solve did not replay")
                values = []
                for mode in ("cold", "wave", "warm"):
                    mesh, pins, hem = sample(length, seed, 4)
                    fixed = mesh.x[pins].copy()
                    if mode == "warm":
                        transfer(cm, result.final, mesh)
                    else:
                        assemble(
                            mesh, length, "wave3" if mode == "wave" else "aligned3"
                        )
                    if np.max(abs(mesh.x[pins] - fixed)) > 0.01:
                        raise ValueError("Mount shifted during initialization")
                    nodes = build_constraints(mesh, cfg, pins.tolist()).node
                    start = locate(mesh, mesh.x, nodes)
                    if mode == "cold":
                        summary = fine["summary"]
                        drop, depth = fine["drop_mm"], fine["depth_mm"]
                    else:
                        res = simulate(mesh, None, cfg, pinned=pins.tolist())
                        if (
                            not np.isfinite(res.final).all()
                            or np.max(abs(res.final[pins] - fixed)) > 0.01
                        ):
                            raise ValueError("Invalid mounted solve")
                        delta = res.final[hem] - res.final[pins[1]]
                        drop, depth = float(-delta[1]), float(delta[2])
                        summary = res.summary()
                    values.append(
                        {
                            "length": length,
                            "seed": seed,
                            "mode": mode,
                            "initial_crossings": start["all"],
                            "drop_mm": drop,
                            "depth_mm": depth,
                            "final_crossings": summary["penetration"][
                                "self_intersecting_edges"
                            ],
                            "static_frame": summary["static_frame"],
                            "gap_mm": summary["seam_alignment_max_mm"],
                            "valid": quality({"summary": summary}),
                        }
                    )
                record_json(dest, {"protocol": sig, "rows": values})
            data = read(dest)
            if data["protocol"] != sig:
                raise ValueError("Wrong previous study")
            rows.extend(data["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "coarse", "fine", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
