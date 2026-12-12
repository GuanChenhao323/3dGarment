"""Read actual DXF layer 14 and triangulated rest boundaries for the same frozen drawings."""

import argparse
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_boundary_lengths import (
    METHODS,
    archive_data,
    dependencies,
    errors,
    failed,
    length,
    lengths,
    metric,
)
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import write
from trace_generated_assembly import graph_for

from sewable.compile.compiler import compile_pattern
from sewable.compile.dxf import (
    LAYER_SEW,
    compare_compiled,
    ezdxf_crosscheck,
    read_dxf,
    write_dxf,
)
from sewable.pipeline.mesh import check_mesh, mesh_pattern


def segments(loop, starts):
    if (
        not starts
        or starts[0] != 0
        or starts[-1] >= len(loop)
        or any(a >= b for a, b in itertools.pairwise(starts))
    ):
        raise ValueError("Invalid edge boundaries")
    closed = np.vstack([loop, loop[0]])
    return [
        length(closed[a : b + 1])
        for a, b in zip(starts, [*starts[1:], len(loop)], strict=True)
    ]


def export(p, ops, path):
    c = compile_pattern(p, graph_for(p, ops) if ops is not None else None)
    write_dxf(c, path)
    back = read_dxf(path)
    ext = ezdxf_crosscheck(path)
    issues = [v.check for v in compare_compiled(c, back, 0.5) if v.status == "fail"]
    if ext is None or ext["audit_errors"]:
        issues.append("external_audit")
    lines = {}
    for piece in c.pieces.values():
        polys = [
            v
            for v in back["blocks"][piece.name]["polylines"]
            if v["layer"] == LAYER_SEW
        ]
        if len(polys) != 1 or not polys[0]["closed"]:
            raise ValueError("Expected one closed sew line")
        loop = polys[0]["pts"]
        if not np.array_equal(loop, metric(piece.sewline.value)):
            raise AssertionError("Unexpected DXF precision or point order")
        for i, v in enumerate(segments(loop, piece.sew_edge_start)):
            lines[piece.panel, i] = v
    return lines, issues, len(c.warnings)


def triangulate(p, h):
    mesh = mesh_pattern(p, h, use_triangle=True)
    lines = {k: length(mesh.rest_2d[ids]) for k, ids in mesh.edge_vertices.items()}
    return lines, check_mesh(mesh, p), 0


def compare(expected, observed, truth, baseline):
    if set(expected) != set(observed):
        raise AssertionError("Changed edge addresses")
    delta = max(abs(expected[k] - observed[k]) for k in expected)
    if delta > 1e-6:
        raise AssertionError(f"Different boundary lengths {delta}")
    actual = errors(observed, truth)
    predicted = errors(expected, truth)
    a, b = failed(actual), failed(predicted)
    return {
        "edges": len(observed),
        "max_nm": round(delta * 1e6),
        "threshold_changes": len(a ^ b),
        "matched": len(actual),
        "previous": len(baseline),
        "over": len(a),
        "harmed": len(a - baseline),
        "fixed": len(baseline - a),
        "bad": sorted(a),
    }


def one(p, ops, baseline, truth, out):
    target = lengths(p)
    result = {}
    for name in ("metric", "mesh25", "mesh10"):
        try:
            if name == "metric":
                with TemporaryDirectory(dir=out) as folder:
                    lines, issues, warnings = export(
                        p, ops, Path(folder) / "pattern.dxf"
                    )
            else:
                lines, issues, warnings = triangulate(p, int(name[4:]))
            result[name] = dict(
                **compare(target[name], lines, truth, baseline),
                issues=issues,
                warnings=warnings,
            )
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            result[name] = {"failure": type(exc).__name__, "message": str(exc)}
    return result


def summarize(rows):
    records = []
    for m in METHODS:
        for stage in ("metric", "mesh25", "mesh10"):
            v = [r["values"][m][stage] for r in rows if m in r["values"]]
            success = [s for s in v if "failure" not in s]
            totals = {
                k: sum(s[k] for s in success)
                for k in (
                    "matched",
                    "previous",
                    "over",
                    "fixed",
                    "harmed",
                    "edges",
                    "warnings",
                    "threshold_changes",
                )
            }
            records.append(
                dict(
                    method=m,
                    stage=stage,
                    n=len(rows),
                    valid=len(v),
                    failures=len(v) - len(success),
                    issues=sum(bool(s["issues"]) for s in success),
                    maximum_nm=max((s["max_nm"] for s in success), default=0),
                    **totals,
                )
            )
    return records


def run(pred, rules, base, archive, draw, solutions, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    load = archive_data(pred, rules, base, archive, draw, solutions, grade)
    marker = grade / "all/done.json"
    proof = read(marker)
    selected = []
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        if digest(grade / name) != proof["files"][name]:
            raise ValueError("Wrong cohort")
        if read(grade / name)["median_count"]["verified"]:
            selected.append(i)
    if len(selected) != 60:
        raise ValueError("Changed conditional sample")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(marker),
            "selected": selected,
            "sampling": digest(Path(__file__).with_name("audit_boundary_lengths.py")),
            "export": digest(Path("sewable/compile/dxf.py")),
            "graph": digest(Path(__file__).with_name("trace_generated_assembly.py")),
            **dependencies(),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(1, 9) if first else selected:
        name = f"case_{i:03d}.json"
        path = out / name
        if not path.exists():
            _score, truth, arms = load(i)
            values = {
                m: one(p, ops, baseline, truth, out)
                for m, (p, ops, baseline) in arms.items()
            }
            record_json(path, {"rank": i, "source": stamp, "values": values})
        row = read(path)
        if row["source"] != stamp or row["rank"] != i:
            raise ValueError("Changed case")
        files[name] = digest(path)
        rows.append(row)
        print(len(rows), flush=True)
    folder = out / ("first" if first else "verified")
    folder.mkdir(exist_ok=True)
    write(folder / "summary.csv", summarize(rows))
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "rules", "base", "archive", "draw", "solutions", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
