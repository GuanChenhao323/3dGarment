"""Separate polyline sampling and coordinate rounding on the lost 8B endpoints."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_boundary_lengths import errors
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired8_transfer import (
    flags,
    load_sources,
    measure,
    private,
    survivors,
    triangulate,
)
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from trace_generated_assembly import graph_for
from verify_boundary_lengths import segments

from sewable.compile.compiler import compile_pattern
from sewable.compile.dxf import (
    LAYER_SEW,
    compare_compiled,
    ezdxf_crosscheck,
    read_dxf,
    write_dxf,
)
from sewable.compile.profile import CompileProfile
from sewable.gen.stitch_program import compact

SOURCE = "417700eaaa7837ebab8771497106a400b23b9c0c1979f3c657ba1791ba94478c"
ARMS = ("geometry_equal", "geometry_procedure")
STAGES = (
    "analytic",
    "flat100",
    "flat25",
    "metric100",
    "metric25",
    "inch100",
    "inch25",
    "mesh25",
    "mesh10",
)


def stats(values):
    if not values or not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("Invalid residuals")
    return {
        "bad": sum(v > 3 for v in values),
        "sensitive": sum(v > 3.000001 for v in values),
        "peak_nm": round(max(values) * 1e6),
    }


def report(lines, truth, ops):
    return {"reference": errors(lines, truth), "own": errors(lines, ops)}


def export(p, ops, cfg, folder):
    c = compile_pattern(p, graph_for(p, ops), profile=cfg)
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "pattern.dxf"
        write_dxf(c, path)
        back = read_dxf(path)
        ext = ezdxf_crosscheck(path)
        if (
            not ext
            or ext["audit_errors"]
            or back["units"] != cfg.units
            or any(v.status == "fail" for v in compare_compiled(c, back, 0.5))
        ):
            raise ValueError("Invalid DXF roundtrip")
    flat = {}
    lines = {}
    for piece in c.pieces.values():
        (poly,) = [
            z
            for z in back["blocks"][piece.name]["polylines"]
            if z["layer"] == LAYER_SEW
        ]
        pts = piece.sewline.value
        if not poly["closed"] or np.shape(pts) != np.shape(poly["pts"]):
            raise ValueError("Changed sewing path")
        grid = np.array(
            [
                [
                    float(f"{float(v) * cfg.unit_scale:.{cfg.decimals}f}")
                    / cfg.unit_scale
                    for v in pt
                ]
                for pt in pts
            ]
        )
        if not np.allclose(grid, poly["pts"], rtol=0, atol=1e-9):
            raise ValueError("Grid mismatch")
        for storage, loop in ((flat, pts), (lines, poly["pts"])):
            for i, x in enumerate(segments(loop, piece.sew_edge_start)):
                storage[piece.panel, i] = x
    return flat, lines, len(c.warnings)


def diagnose(folder, shape, prev):
    p, ops, truth, joint = shape
    out = {
        "analytic": report(
            {
                (k, i): float(e.length())
                for k, v in p.panels.items()
                for i, e in enumerate(v.edges)
            },
            truth,
            ops,
        )
    }
    if joint != prev["joint"]:
        raise ValueError("Parent changed")
    for tol in (100, 25):
        for name, units in (("metric", "METRIC"), ("inch", "ENGLISH")):
            cfg = CompileProfile(chord_tol_mm=tol / 1000, units=units)
            if cfg.cutter_spacing_mm != 3:
                raise ValueError("Spacing drift")
            flat, lines, w = export(p, ops, cfg, folder)
            if (
                tol == 100
                and name == "metric"
                and measure(lines, truth, ops, [], w) != prev["dxf"]
            ):
                raise ValueError("Original DXF changed")
            z = report(flat, truth, ops)
            if out.setdefault(f"flat{tol}", z) != z:
                raise ValueError("Units changed pre-rounding geometry")
            out[f"{name}{tol}"] = report(lines, truth, ops)
    for size in (25, 10):
        lines, issues, w = triangulate(p, size)
        if issues or (
            size == 25 and measure(lines, truth, ops, issues, w) != prev["mesh"]
        ):
            raise ValueError("Mesh audit drift")
        out[f"mesh{size}"] = report(lines, truth, ops)
    return out


def tables(rows):
    if tuple(r["arm"] for r in rows) != ARMS:
        raise ValueError("Wrong losses")
    output = []
    for k in STAGES:
        for domain in ("reference", "own"):
            checks = [stats(r["stages"][k][domain]) for r in rows]
            output.append(
                {
                    "stage": k,
                    "domain": domain,
                    "n": len(checks),
                    "lost": sum(x["bad"] > 0 for x in checks),
                    "bad": sum(x["bad"] for x in checks),
                    "above_epsilon": sum(x["sensitive"] for x in checks),
                    "max_nm": max(x["peak_nm"] for x in checks),
                }
            )
    return {"conversion_precision.csv": output}


def losses(src, idx):
    lost = []
    for i in range(1, 501):
        r = checked(src, idx, i)
        for k, v in r["outputs"].items():
            z = flags(v)
            if not z["retained"] or z["joint"] > z["retained_joint"]:
                lost.append((k, i, v, r["input"]))
    if tuple(k for k, *_ in sorted(lost)) != ARMS:
        raise ValueError("Unexpected lost parents")
    return sorted(lost)


def run(val, adr, refs, root, first, published):
    private(root)
    src = root / "paired8_transfer"
    m, idx = inputs(src, "all", "paired8_transfer")
    sources, get, raw, cases, texts, truth = load_sources(val, adr, refs)
    if (
        sources != m["sources"]
        or digest(src / "all/done.json") != SOURCE
        or any(
            digest(Path("sewable") / (k + ".py")) != v for k, v in m["modules"].items()
        )
    ):
        raise ValueError("Transfer inputs changed")
    out = root / "paired8_precision"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {**m["helpers"], **signature(("paired8_transfer",))},
        "source": SOURCE,
        "plan": digest(Path("docs/paired8-precision.md")),
    }
    if published:
        prev, files = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, files, i) for i in (1, 2)])
        if prev != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Published results changed")
        print("Verified precision diagnostics")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    files = {}
    for j, (arm, i, v, sig) in enumerate(losses(src, idx)[: 1 if first else 2], 1):
        d, g, h = get(i)
        if h != sig:
            raise ValueError("Different parents")
        shape = survivors(i, d, g, raw, cases[i - 1], texts, truth[i - 1])[arm]
        z = diagnose(out, shape, v)
        row = {
            "rank": j,
            "arm": arm,
            "source": digest(out / "protocol.json"),
            "parent": i,
            "input": idx[f"case_{i:03d}.json"],
            "stages": z,
        }
        if old and j == 1 and compact(checked(out, old, j)) != compact(row):
            raise ValueError("Pilot drift")
        name = f"case_{j:03d}.json"
        record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
