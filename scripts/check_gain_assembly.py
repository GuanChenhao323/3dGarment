"""Replay exact rest meshes for topology-filtered intersections and run reference controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from diagnose_assembly_stages import intersections
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from trace_gain_assembly import ARMS, prepare
from trace_generated_assembly import assemble

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def measure(folder, p, body, cfg):
    z = read(folder / "audit.json")["xpbd"]
    if (
        z["sha256"] != digest(folder / "pattern.npz")
        or z["frames_simulated"] != 240
        or z["stopped_by"] != "frame_cap"
    ):
        raise ValueError("Incomplete simulation")
    mesh = mesh_pattern(p, 25, use_triangle=True)
    mesh.x = place_metadata(mesh, p)
    counts = {}
    nodes = build_constraints(mesh, cfg).node
    with np.load(folder / "pattern.npz", allow_pickle=False) as f:
        for k, a in (
            ("rest", mesh.rest_2d),
            ("faces", mesh.faces),
            ("start", mesh.x),
            ("vertex_panel", mesh.vertex_panel),
        ):
            np.testing.assert_array_equal(a, f[k])
        frames = list(f["frames"])
        np.testing.assert_array_equal(
            f["final"].astype(f["history"].dtype), f["history"][frames.index(239)]
        )
        for name, x in [("start", mesh.x)] + [
            (f"f{i}", f["final"] if i == 239 else f["history"][frames.index(i)])
            for i in (0, 40, 60, 239)
        ]:
            hits, nonlocal_hits, same = intersections(x, mesh, nodes)
            counts[name + "_raw"] = hits
            counts[name + "_remote"] = nonlocal_hits
            counts[name + "_same"] = same
        counts.update(
            inside=int((body.sdf(f["final"]) < 0).sum()),
            start_inside=int((body.sdf(mesh.x) < 0).sum()),
            drop_um=round(1000 * float(mesh.x[:, 1].mean() - f["final"][:, 1].mean())),
        )
    counts.update(
        vertices=z["vertices"],
        faces=z["faces"],
        frames=z["frames_simulated"],
        strain95_ppm=round(z["p95_abs_strain"] * 1e6),
        seam_mean_um=round(z["seam_alignment_mean_mm"] * 1000),
        seam_max_um=round(z["seam_alignment_max_mm"] * 1000),
        converged=int(z["converged"]),
    )
    return counts


def run(paired, refs, vec, common, base, grade, assembly, out, first):
    meta, records = inputs(assembly, "all", "trace_gain_assembly")
    roots = (vec, common, base, grade)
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
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["inputs"] != [digest(p / "all/done.json") for p in roots]
        or any(
            digest(Path("sewable") / (k + ".py")) != v
            for k, v in meta["modules"].items()
        )
        or read(grade / "protocol.json")["refs"] != digest(refs)
        or read(vec / "protocol.json")["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Different simulation or cases")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(
                    (
                        "trace_gain_assembly",
                        "diagnose_assembly_stages",
                        "score_coupled_images",
                    )
                ),
            },
            "assembly": digest(assembly / "all/done.json"),
            "refs": digest(refs),
        },
    )
    body = procedural_body()
    cfg = XPBDConfig.from_dict(meta["cfg"])
    validation = cohort(paired, refs)
    files = {}
    rows = []
    for idx, i in enumerate(meta["indices"]):
        if first and idx:
            break
        label = f"layout_{idx + 1}"
        cases, _ = prepare(
            *(checked(p, h, i) for p, h in zip(roots, locks, strict=True))
        )
        for m in (*ARMS, "reference"):
            if m == "reference":
                folder = out / label
                folder.mkdir(exist_ok=True)
                p, _ = reference(validation[i - 1])
                if not (folder / "audit.json").exists():
                    value = assemble(p, body, cfg, 25, folder / "pattern.npz")
                    record_json(
                        folder / "audit.json", json.loads(compact({"xpbd": value}))
                    )
                for file in ("audit.json", "pattern.npz"):
                    files[f"{label}/{file}"] = digest(folder / file)
            else:
                folder = assembly / label / m
                if digest(folder / "audit.json") != records[f"{label}/{m}/audit.json"]:
                    raise ValueError("Changed audit")
                p = cases[m][0]
            result = measure(folder, p, body, cfg)
            if m != "reference":
                old = read(folder / "audit.json")["fields"]
                if (
                    old["intersection_start"] != result["start_raw"]
                    or old["intersection_end"] != result["f239_raw"]
                ):
                    raise ValueError("Changed intersection count")
            rows.append({"subset": label, "method": m, **result})
            print(label, m, result["f239_remote"], flush=True)
    finish(out, "first" if first else "all", files, {"contacts.csv": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "refs", "vec", "common", "base", "grade", "assembly", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
