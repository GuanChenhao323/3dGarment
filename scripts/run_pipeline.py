#!/usr/bin/env python
"""D1–D5 end to end: pattern file -> mesh -> placement -> XPBD drape -> report JSON + HTML viewer.

    python scripts/run_pipeline.py PATTERN [--body procedural|BODY.obj] [--config configs/xpbd_default.yaml]
        [--fabric cotton|denim|silk] [--mesh-mm 10] [--placement auto|metadata|heuristic]
        [--offset-mm X Y Z] [--backend auto|numpy|warp] [--frame-cap N] [--check] [--out OUTDIR]

PATTERN: GarmentCode/GCD spec JSON, gslm-lite JSON, PatternGSL JSON or ASTM/AAMA DXF (no stitches -> no sewing).
Outputs in OUTDIR: <name>.report.json (D5), <name>.drape.html + <name>.drape.panels.png (D4), <name>.mesh.npz.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sewable.pipeline.parse import load_any                       # noqa: E402
from sewable.pipeline.mesh import mesh_pattern                    # noqa: E402
from sewable.pipeline.body import procedural_body, load_obj_body  # noqa: E402
from sewable.pipeline.place import initial_placement              # noqa: E402
from sewable.pipeline.xpbd import XPBDConfig, simulate            # noqa: E402
from sewable.pipeline.viewer import write_html_viewer             # noqa: E402
from sewable.pipeline.report import write_report                  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pattern")
    ap.add_argument("--body", default="procedural")
    ap.add_argument("--body-units", default="auto")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "xpbd_default.yaml"))
    ap.add_argument("--fabric", default=None)
    ap.add_argument("--mesh-mm", type=float, default=10.0)
    ap.add_argument("--placement", default="auto", choices=["auto", "metadata", "heuristic"])
    ap.add_argument("--offset-mm", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                    help="translation added to GCD placements (body frame alignment)")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--frame-cap", type=int, default=None)
    ap.add_argument("--check", action="store_true", help="embed a SewCheck report (requires sewable.check)")
    ap.add_argument("--out", default="out_pipeline")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pattern = load_any(a.pattern)
    name = pattern.name or Path(a.pattern).stem
    timings = {"parse_s": time.time() - t0}

    t = time.time()
    mesh = mesh_pattern(pattern, a.mesh_mm)
    timings["mesh_s"] = time.time() - t
    np.savez_compressed(out / f"{name}.mesh.npz", rest_2d=mesh.rest_2d, faces=mesh.faces, vertex_panel=mesh.vertex_panel)

    t = time.time()
    body = procedural_body() if a.body == "procedural" else load_obj_body(a.body, units=a.body_units)
    timings["body_s"] = time.time() - t

    t = time.time()
    placed = initial_placement(mesh, body, pattern, mode=a.placement, offset_mm=a.offset_mm)
    timings["place_s"] = time.time() - t

    overrides = {}
    if a.backend:
        overrides["backend"] = a.backend
    if a.frame_cap:
        overrides["frame_cap"] = a.frame_cap
    cfg = XPBDConfig.from_yaml(a.config, fabric=a.fabric, **overrides) if Path(a.config).exists() \
        else XPBDConfig(fabric=a.fabric or "cotton", **overrides)

    def progress(frame, x, info):
        if frame % 100 == 0:
            print(f"  frame {frame}: moving {info['moving_fraction'] * 100:.1f} %", flush=True)

    sim = simulate(placed, body, cfg, callback=progress)
    timings["simulate_s"] = sim.runtime_s

    check = None
    if a.check:
        try:
            from sewable.check import check_pattern
            check = check_pattern(pattern)
        except Exception as exc:  # noqa: BLE001 - optional stage
            check = {"error": f"SewCheck unavailable: {exc}"}
    rep = write_report(sim, check, out / f"{name}.report.json", mesh=placed, pattern=pattern, extra={"timings": timings})
    paths = write_html_viewer(sim, pattern, out / f"{name}.drape.html", mesh=placed, body=body)
    print(json.dumps({"summary": sim.summary(), "report": str(out / f"{name}.report.json"), **paths,
                      "placement": {k: v for k, v in placed.meta["placement"].items() if k != "panels"},
                      "mesh": mesh.summary(), "timings": timings}, indent=1, default=str))
    return 0 if rep["convergence"]["converged"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
