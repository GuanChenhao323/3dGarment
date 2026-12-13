"""Trace one verified gain per generated layout from editable joins to digital assembly."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_boundary_lengths import dependencies, errors, failed
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, read, record_json
from run_free_boundary import attempt
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_generated_assembly import pairs
from trace_generated_assembly import assemble
from verify_boundary_lengths import export, triangulate

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.xpbd import XPBDConfig

ARMS = ("post", "separate", "edit")


def prepare(v, c, b, g):
    if not g["scores"]["separate"]["gain"]:
        raise ValueError("Not a gain")
    obj = v["drafts"]["free"]["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    truth = b["proof"]["free"]["initial"]["ops"]
    if len(truth) != len(p.stitches):
        raise ValueError("Incomplete source")
    lookup = {pair(*o[1:3]): i for i, o in enumerate(truth)}
    cases = {}
    for m in ARMS[:2]:
        entry = c["entries"][c["owners"][m]]
        q = restore(p, **entry["solution"]["step"])
        if displacement(p, q) > 10.00001:
            raise ValueError("Projection budget exceeded")
        cases[m] = (q, entry["ops"], truth)
    q, ops, _ = cases["separate"]
    if any(residual(q, o) > 3 for o in truth):
        raise ValueError("New source error")
    i = next(j for j, o in enumerate(ops) if o[0] == "gather")
    j = lookup[pair(*ops[i][1:3])]
    if truth[j][:3] != ops[i][:3]:
        raise ValueError("Wrong edit direction")

    def larger(rows, k):
        a = rows.copy()
        a[k] = [*rows[k][:3], rows[k][3] * 1.05]
        return a

    changed = larger(ops, i)
    edit = attempt(q, changed, True, True)
    if edit["status"] != "ok":
        raise ValueError("Edit solve failed")
    revised = restore(q, **edit["step"])
    if displacement(q, revised) > 10.00001:
        raise ValueError("Edit budget exceeded")
    cases["edit"] = (revised, changed, larger(truth, j))
    return cases, j


def process(folder, case, j, body, cfg):
    p, ops, truth = case
    vals = [residual(p, o) for o in truth]
    result = {
        "reference": vals,
        "own": [residual(p, o) for o in ops],
        "target": j,
        "program": ops,
        "pattern": p.to_json(),
    }
    record_json(folder / "source.json", json.loads(compact(result)))
    audit = {"source": digest(folder / "source.json")}
    if (folder / "audit.json").exists():
        old = read(folder / "audit.json")
        if old["source"] != audit["source"] or any(
            digest(folder / k) != v for k, v in old["files"].items()
        ):
            raise ValueError("Changed pilot")
        return old
    fields = {
        "joins": len(vals),
        "bad": len(failed(vals)),
        "own_bad": len(failed(result["own"])),
        "target_um": round(1000 * vals[j]),
    }
    for stage in ("dxf", "mesh"):
        try:
            lines, issues, warnings = (
                export(p, ops, folder / "pattern.dxf")
                if stage == "dxf"
                else triangulate(p, 25)
            )
            v = errors(lines, truth)
            audit[stage] = {
                "issues": list(issues),
                "warnings": warnings,
                "reference": v,
            }
            fields.update(
                {
                    stage + "_ok": int(not issues),
                    stage + "_bad": len(failed(v)),
                    stage + "_target_um": round(1000 * v[j]),
                }
            )
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            audit[stage] = {"failure": str(exc)}
            fields.update(
                {stage + "_ok": 0, stage + "_bad": -1, stage + "_target_um": -1}
            )
    measures = (
        "frames",
        "vertices",
        "intersection_start",
        "intersection_end",
        "penetrating",
        "max_penetration_um",
        "strain95_ppm",
        "seam_mean_um",
        "seam_max_um",
        "converged",
    )
    fields.update(dict.fromkeys(measures, -1))
    fields["ran"] = 0
    try:
        z = assemble(p, body, cfg, 25, folder / "pattern.npz")
        audit["xpbd"] = z
        with np.load(folder / "pattern.npz", allow_pickle=False) as data:
            init = pairs(data["start"], data["faces"])
            final = pairs(data["final"], data["faces"])
            inside = int((body.sdf(data["final"]) < 0).sum())
        fields.update(
            frames=z["frames_simulated"],
            vertices=z["vertices"],
            intersection_start=init,
            intersection_end=final,
            penetrating=inside,
            max_penetration_um=round(1000 * max(0, -z["min_body_distance_mm"])),
            strain95_ppm=round(1e6 * z["p95_abs_strain"]),
            seam_mean_um=round(1000 * z["seam_alignment_mean_mm"]),
            seam_max_um=round(1000 * z["seam_alignment_max_mm"]),
            converged=int(z["converged"]),
            ran=int(z["frames_simulated"] == 240 and z["stopped_by"] == "frame_cap"),
        )
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        audit["failure"] = str(exc)
    audit["fields"] = fields
    audit["files"] = {
        k: digest(folder / k)
        for k in ("pattern.npz", "pattern.dxf")
        if (folder / k).is_file()
    }
    record_json(folder / "audit.json", json.loads(compact(audit)))
    return audit


def run(vec, common, base, grade, out, first):
    roots = (vec, common, base, grade)
    names = (
        "draw_panel_vectors",
        "project_common_start",
        "grade_panel_vectors",
        "grade_action_lookup",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[-1]["inputs"][:3] != hashes[:3]
    ):
        raise ValueError("Wrong source")
    indices = {}
    count = 0
    for i in range(1, 501):
        g = checked(grade, locks[-1], i)
        if g["scores"]["separate"]["gain"]:
            count += 1
            indices.setdefault(g["stream"], i)
    if len(indices) != 3 or count != 21:
        raise ValueError("Changed selection")
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    body = procedural_body()
    out.mkdir(exist_ok=True, parents=True)
    dep = dependencies()
    protocol = {
        "code": digest(Path(__file__)),
        "helpers": {
            **meta[-1]["helpers"],
            **dep["helpers"],
            **signature(
                (
                    *names,
                    "trace_generated_assembly",
                    "summarize_generated_assembly",
                    "verify_boundary_lengths",
                    "audit_boundary_lengths",
                )
            ),
        },
        "modules": {
            **dep["modules"],
            **{
                k: digest(Path("sewable") / (k + ".py"))
                for k in (
                    "pipeline/xpbd",
                    "pipeline/xpbd_warp",
                    "pipeline/body",
                    "pipeline/place",
                    "compile/dxf",
                )
            },
        },
        "inputs": hashes,
        "indices": list(indices.values()),
        "cfg": cfg.to_dict(),
        "spacing": 25,
    }
    record_json(out / "protocol.json", json.loads(compact(protocol)))
    rows = []
    files = {}
    from direct_gather_mode import finish

    for idx, i in enumerate(indices.values()):
        if first and idx:
            break
        f = f"case_{i:03d}.json"
        v, c, b, g = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        if g["input"][:3] != [h[f] for h in locks[:3]]:
            raise ValueError("Wrong case")
        cases, j = prepare(v, c, b, g)
        for m in ARMS[:1] if first else ARMS:
            key = f"layout_{idx + 1}"
            folder = out / key / m
            folder.mkdir(parents=True, exist_ok=True)
            z = process(folder, cases[m], j, body, cfg)
            files[str((folder / "audit.json").relative_to(out))] = digest(
                folder / "audit.json"
            )
            rows.append({"subset": key, "method": m, **z["fields"]})
            print(key, m, z["fields"]["ran"], flush=True)
    finish(out, "first" if first else "all", files, {"assembly.csv": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("vec", "common", "base", "grade", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
