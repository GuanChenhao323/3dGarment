"""Paired DXF and CPU XPBD diagnostics on archived image-generated patterns."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from repair_rectangular_panels import residual
from solve_local_seam_graph import solve_local

from sewable.compile.compiler import compile_pattern
from sewable.compile.dxf import compare_compiled, ezdxf_crosscheck, read_dxf, write_dxf
from sewable.core.constraints import Constraint, ConstraintGraph
from sewable.gen.schema import text_to_pattern
from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, seam_alignment, simulate


def graph_for(p, ops):
    graph = ConstraintGraph()
    for i, op in enumerate(ops):
        kind, a, b, *v = op
        args = {"a": tuple(a), "b": tuple(b)}
        if kind != "seam_equal":
            args["r" if kind == "gather" else "r_max"] = v[0]
        graph.add(Constraint(kind, args, "predicted", id=f"model:{i}"))
    if graph.validate_against(p):
        raise ValueError("Invalid program")
    return graph


def edit(p, ops):
    target = next(i for i, op in enumerate(ops) if op[0] == "gather")
    before = ops[target]
    after = [*before[:3], round(1.05 * before[3], 5)]
    changed = list(ops)
    changed[target] = after
    result = solve_local(p, changed)
    return (
        result,
        changed,
        {
            "target": target,
            "before": before[3],
            "requested": after[3],
            "initial_error_mm": residual(p, after),
            "final_error_mm": residual(result, after),
            "max_l1_mm": max(
                float(np.abs(v.vertices - p.panels[k].vertices).sum(axis=1).max())
                for k, v in result.panels.items()
            ),
            "new_violations": sum(
                residual(p, x) <= 3 < residual(result, x)
                for k, x in enumerate(ops)
                if k != target
            ),
        },
    )


def prepare(source, scores, i, arm):
    protocol = read(scores / "protocol.json")
    ranks = read(source / "protocol.json")["ranks"]
    path = source / f"case_{i:03d}.json"
    if (
        digest(source / "protocol.json") != protocol["predictor"]
        or digest(path) != protocol["cases"][ranks.index(i)]
        or digest(Path(__file__).with_name("solve_local_seam_graph.py"))
        != protocol["solver"]
    ):
        raise ValueError("Source or solver changed")
    item = read(path)
    trace = read(scores / f"trace_{i:03d}.json")
    if item["id"] != trace["id"] or item["rank"] != i:
        raise ValueError("Mismatched rank")
    inp = text_to_pattern(item["raw"])[0]
    base = "predicted" if arm == "edit" else arm
    saved = trace["arms"][base]
    ops = saved["operations"]
    p = solve_local(inp, ops) if ops else inp
    if json.loads(compact(p.to_json())) != saved["pattern"]:
        raise ValueError("Geometry replay differs")
    extra = {}
    if arm == "edit":
        p, ops, extra = edit(p, ops)
        op = ops[extra["target"]]
        oracle = {
            pair(*x[1:3]): x for x in trace["arms"]["declared_matched"]["operations"]
        }
        ref = oracle.get(pair(*op[1:3]))
        extra["reference_agrees_type_side"] = bool(ref and ref[:3] == op[:3])
        if extra["reference_agrees_type_side"]:
            extra["independent_error_mm"] = residual(p, [*ref[:3], 1.05 * ref[3]])
        if extra["max_l1_mm"] > 10.00001:
            raise ValueError("Edit budget exceeded")
    info = {
        "id": item["id"],
        "rank": i,
        "arm": arm,
        "edit": extra,
        "raw_or_parent_t2": saved["report"]["summary"]["T2"]["status"],
        "operations": ops,
        "pattern": p.to_json(),
    }
    return p, graph_for(p, ops) if ops else None, info


def export(p, graph, path):
    compiled = compile_pattern(p, graph)
    write_dxf(compiled, path)
    checks = compare_compiled(compiled, read_dxf(path), 0.5)
    external = ezdxf_crosscheck(path)
    errors = [x.check for x in checks if x.status == "fail"]
    values = [
        x.value
        for x in checks
        if x.check.endswith(("_sewline", "_cutline")) and x.value is not None
    ]
    return {
        "pass": not errors and external is not None and external["audit_errors"] == 0,
        "errors": errors,
        "audit_errors": None if external is None else external["audit_errors"],
        "max_deviation_mm": max(values, default=None),
        "pieces": len(compiled.pieces),
        "warnings": compiled.warnings,
        "checks": [asdict(x) for x in checks],
        "sha256": digest(path),
    }


def assemble(p, body, cfg, h, path):
    if not all("translation" in panel.placement for panel in p.panels.values()):
        raise ValueError("Missing generated placement")
    mesh = mesh_pattern(p, h, use_triangle=True)
    mesh.x = place_metadata(mesh, p)
    start = np.array(mesh.x, copy=True)
    initial = float(np.mean(seam_alignment(start, mesh)[0]))
    result = simulate(mesh, body, cfg)
    if not np.isfinite(result.final).all():
        raise ArithmeticError("Nonfinite drape")
    np.savez_compressed(
        path,
        rest=mesh.rest_2d,
        faces=mesh.faces,
        start=start,
        final=result.final,
        vertex_panel=mesh.vertex_panel,
        history=np.array(result.positions),
        frames=np.array(result.frames),
    )
    edges = mesh.edges()

    def lengths(v):
        return np.linalg.norm(v[edges[:, 1]] - v[edges[:, 0]], axis=1)

    strain = np.abs(lengths(result.final) / np.maximum(lengths(mesh.rest_2d), 1e-9) - 1)
    return {
        **result.summary(),
        "initial_seam_mean_mm": initial,
        "vertices": mesh.n_vertices,
        "faces": len(mesh.faces),
        "min_angle": mesh.quality["min_angle_deg"],
        "n_seams": len(mesh.seam_pairs),
        "p95_abs_strain": float(np.percentile(strain, 95)),
        "min_body_distance_mm": float(np.min(body.sdf(result.final))),
        "initial_inside": int((body.sdf(start) < 0).sum()),
        "stopped_by": result.meta["stopped_by"],
        "converged": result.converged,
        "sha256": digest(path),
    }


def run(a):
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=a.frames,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    body = procedural_body()
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        json.loads(
            compact(
                {
                    "code": digest(Path(__file__)),
                    "source": digest(a.source / "protocol.json"),
                    "scores": digest(a.scores / "protocol.json"),
                    "mesh_mm": a.spacing,
                    "config": cfg.to_dict(),
                    "avatar": "procedural_body()",
                    "simulator": digest(Path("sewable/pipeline/xpbd_warp.py")),
                    "mesher": digest(Path("sewable/pipeline/mesh.py")),
                }
            )
        ),
    )
    cases = [(i, arm) for i in (1, 4) for arm in ("raw", "equal", "predicted")] + [
        (1, "edit")
    ]
    for i, arm in cases[:1] if a.first else cases:
        name = f"{i:03d}_{arm}"
        path = a.out / name
        if (path / "result.json").exists():
            stored = read(path / "result.json")
            for k, ext in (("dxf", "dxf"), ("xpbd", "npz")):
                if "sha256" in stored[k] and stored[k]["sha256"] != digest(
                    path / f"pattern.{ext}"
                ):
                    raise ValueError("Changed output")
            continue
        path.mkdir(exist_ok=True)
        p, graph, source = prepare(a.source, a.scores, i, arm)
        record_json(path / "source.json", json.loads(compact(source)))
        result = {}
        for stage, fn in (
            ("dxf", partial(export, p, graph, path / "pattern.dxf")),
            ("xpbd", partial(assemble, p, body, cfg, a.spacing, path / "pattern.npz")),
        ):
            try:
                result[stage] = fn()
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                result[stage] = {"failure": str(exc), "error_type": type(exc).__name__}
            print(
                name,
                stage,
                {
                    k: v
                    for k, v in result[stage].items()
                    if k not in ("checks", "warnings", "sha256")
                },
                flush=True,
            )
        record_json(path / "result.json", json.loads(compact(result)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "scores", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--frames", type=int, default=240)
    p.add_argument("--spacing", type=float, default=25.0)
    run(p.parse_args())
