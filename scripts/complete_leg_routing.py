"""Keep rejected guides in the denominator and verify the original pilot."""

import argparse
import csv
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from route_inseams import guides, hems, measure, simulate_to
from seam_fragments import signature
from trace_gain_assembly import ARMS, prepare

from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def replay(p, parent, rel, hashes):
    audit = parent / rel / "audit.json"
    path = parent / rel / "pattern.npz"
    info = read(audit)["xpbd"]
    if (
        digest(audit) != hashes[rel + "/audit.json"]
        or digest(path) != info["sha256"]
        or info["frames_simulated"] != 240
    ):
        raise ValueError("Invalid archive")
    mesh = mesh_pattern(p, 25, use_triangle=True)
    mesh.x = place_metadata(mesh, p)
    with np.load(path, allow_pickle=False) as h:
        for k, a in (
            ("rest", mesh.rest_2d),
            ("faces", mesh.faces),
            ("vertex_panel", mesh.vertex_panel),
            ("start", mesh.x),
        ):
            np.testing.assert_array_equal(a, h[k])
    return mesh, path, info


def run(vec, common, base, grade, assembly, pilot, out):
    meta, af = inputs(assembly, "all", "trace_gain_assembly")
    pm, pf = inputs(pilot, "first", "route_inseams")
    roots = (vec, common, base, grade)
    cfg = XPBDConfig.from_dict(meta["cfg"])
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["assembly"] != digest(assembly / "all/done.json")
        or not pm["generated"]
        or meta["inputs"] != [digest(p / "all/done.json") for p in roots]
        or any(
            digest(Path("sewable") / (k + ".py")) != v
            for k, v in meta["modules"].items()
        )
        or meta["indices"] != [9, 99, 107]
    ):
        raise ValueError("Source mismatch")
    locks = [
        inputs(p, "all", n)[1]
        for p, n in zip(
            roots,
            (
                "draw_panel_vectors",
                "project_common_start",
                "grade_panel_vectors",
                "grade_action_lookup",
            ),
            strict=True,
        )
    ]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "pilot": digest(pilot / "first/done.json"),
            "assembly": pm["assembly"],
            "helpers": signature(
                (
                    "route_inseams",
                    "trace_gain_assembly",
                    "diagnose_assembly_stages",
                    "direct_gather_mode",
                )
            ),
        },
    )
    body = procedural_body()
    rows = []
    files = {}
    for idx, i in enumerate(meta["indices"], 1):
        label = f"layout_{idx}"
        prepared, _ = prepare(
            *(checked(p, h, i) for p, h in zip(roots, locks, strict=True))
        )
        for method in ARMS:
            rel = label + "/" + method
            mesh, original, z = replay(prepared[method][0], assembly, rel, af)
            cs = build_constraints(mesh, cfg)
            rings = hems(mesh)
            print(rel, flush=True)
            trial = [("control", original, z)]
            try:
                guides(mesh)
            except ValueError as exc:
                if str(exc) != "Expected two inseams" or idx != 2:
                    raise
                print("rejected", flush=True)
            else:
                if idx == 1:
                    folder = pilot / rel
                    for name in ("guide.npz", "guide.json"):
                        if digest(folder / name) != pf[rel + "/" + name]:
                            raise ValueError("Changed pilot")
                    guided = read(folder / "guide.json")
                else:
                    folder = out / rel
                    folder.parent.mkdir(exist_ok=True)
                    guided = simulate_to(folder, mesh, body, cfg)
                    for name in ("guide.npz", "guide.json"):
                        files[rel + "/" + name] = digest(folder / name)
                trial.append(("guide", folder / "guide.npz", guided))
            for arm, path, record in trial:
                with np.load(path, allow_pickle=False) as h:
                    hist = h["history"]
                    frames = list(h["frames"])
                    np.testing.assert_array_equal(
                        h["final"].astype(hist.dtype), hist[frames.index(239)]
                    )
                    for f in [-1, 0, 10, 40, 60, 239]:
                        x = (
                            mesh.x
                            if f == -1
                            else h["final"]
                            if f == 239
                            else hist[frames.index(f)].astype(float)
                        )
                        counts = measure(
                            x, body, mesh, cs, rings, record["converged"], f == 239
                        )
                        rows.append(
                            {
                                "subset": label,
                                "method": method,
                                "arm": arm,
                                "frame": f,
                                **counts,
                                "rejected": 0,
                            }
                        )
            if len(trial) == 1:
                for row in rows[-6:]:
                    rows.append(
                        {
                            **row,
                            "arm": "guide",
                            **dict.fromkeys(counts, ""),
                            "rejected": 1,
                        }
                    )
        if idx == 1:
            with (pilot / "first/leg_generated.csv").open() as file:
                if list(csv.DictReader(file)) != [
                    {k: str(v) for k, v in row.items() if k != "rejected"}
                    for row in rows
                ]:
                    raise ValueError("Pilot replay changed")
    finish(out, "all", files, {"leg_generated.csv": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("vec", "common", "base", "grade", "assembly", "pilot", "out"):
        ap.add_argument(name, type=Path)
    run(**vars(ap.parse_args()))
