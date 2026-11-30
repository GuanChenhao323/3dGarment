"""`sewable` command line: one entry point wiring the packages together.

    sewable check   PATTERN [--graph G] [--json OUT]            SewCheck report (T0–T2, T2g)
    sewable solve   PATTERN --graph G -o OUT                     project onto the constraint graph
    sewable export  PATTERN [--graph G] -o OUT.dxf [--profile P] compile + ASTM D6673 DXF + round trip
    sewable pipeline PATTERN -o OUTDIR [--config xpbd.yaml]      mesh, place, XPBD drape, viewer, report
    sewable text    PATTERN [--graph G] [--compact]              serialise to the generator text format
    sewable selftest                                             run the unit-test suite
    sewable band-record PATTERN -o RECORD                        store a native band height and pivot
    sewable band-receive PATTERN --operation MODE -o OUT         preserve or reverse an identified height edit

Heavy packages are imported lazily so that `sewable check` works without warp/torch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional


def cmd_band_record(a):
    from sewable.solver.waistband_grade import height_record

    record = height_record(json.loads(Path(a.pattern).read_bytes()))
    with Path(a.out).open("xb") as f:
        f.write(record)
    return 0


def cmd_band_receive(a):
    received = Path(a.pattern).read_bytes()
    if a.operation == "substitution":
        import yaml
        from sewable.solver.waistband_grade import reverse_recorded_grade

        if not a.record or not a.body:
            raise ValueError("Reversing a substitution requires --record and --body")
        body = yaml.safe_load(Path(a.body).read_bytes())["body"]
        revised = reverse_recorded_grade(json.loads(received), Path(a.record).read_bytes(), body)
        received = (json.dumps(revised, allow_nan=False) + "\n").encode()
    with Path(a.out).open("xb") as f:
        f.write(received)
    return 0


def _load(pattern_path: str, graph_path: Optional[str]):
    from sewable.pipeline.parse import load_any
    from sewable.core import ConstraintGraph, seam_relations_from_stitches
    pattern = load_any(pattern_path)
    if graph_path:
        graph = ConstraintGraph.load(graph_path)
    else:
        sidecar = Path(pattern_path).with_suffix("").with_suffix(".constraints.json") if pattern_path.endswith(".pattern.json") else None
        if sidecar and sidecar.exists():
            graph = ConstraintGraph.load(sidecar)
        elif pattern.stitches:
            graph = seam_relations_from_stitches(pattern, provenance="derived")
        else:
            graph = None
    return pattern, graph


def cmd_check(a) -> int:
    from sewable.check import check_pattern
    pattern, graph = _load(a.pattern, a.graph)
    rep = check_pattern(pattern, graph=graph)
    if a.json:
        Path(a.json).write_text(json.dumps(rep.to_json(), indent=1))
    print(json.dumps(rep.summary(), indent=1))
    print("SPR:", rep.spr())
    return 0 if rep.spr() else 1


def cmd_solve(a) -> int:
    from sewable.solver import solve
    pattern, graph = _load(a.pattern, a.graph)
    if graph is None:
        print("no constraint graph and no stitches to derive one from", file=sys.stderr)
        return 2
    r = solve(pattern, graph)
    print(json.dumps({"converged": r.converged, "reason": getattr(r, "reason", None), "iterations": r.iterations,
                      "max_residual_mm": r.max_residual_mm, "unsolvable": r.unsolvable, "moved_mm": r.moved_mm}, indent=1, default=str))
    r.pattern.save(a.out)
    return 0 if r.converged else 1


def cmd_export(a) -> int:
    from sewable.compile import CompileProfile, compile_pattern, write_dxf, roundtrip
    pattern, graph = _load(a.pattern, a.graph)
    if graph is None:
        from sewable.core import ConstraintGraph
        graph = ConstraintGraph()
    profile = CompileProfile.from_yaml(a.profile) if a.profile and hasattr(CompileProfile, "from_yaml") else CompileProfile()
    compiled = compile_pattern(pattern, graph, profile)
    write_dxf(compiled, a.out)
    items = roundtrip(pattern, graph, a.out)
    bad = [i for i in items if getattr(i, "status", "") == "fail"]
    print(f"wrote {a.out}; round-trip items: {len(items)}, failures: {len(bad)}")
    for i in bad:
        print("  ", i)
    return 0 if not bad else 1


def cmd_pipeline(a) -> int:
    import runpy
    sys.argv = ["run_pipeline.py", a.pattern, a.out] + (["--config", a.config] if a.config else [])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "run_pipeline.py"), run_name="__main__")
    return 0


def cmd_text(a) -> int:
    from sewable.gen import pattern_to_text
    pattern, graph = _load(a.pattern, a.graph)
    print(pattern_to_text(pattern, graph, compact_mirror=a.compact))
    return 0


def cmd_selftest(a) -> int:
    import unittest
    root = Path(__file__).resolve().parents[1]
    suite = unittest.defaultTestLoader.discover(str(root / "tests"), top_level_dir=str(root))
    res = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if res.wasSuccessful() else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="sewable", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check"); p.add_argument("pattern"); p.add_argument("--graph"); p.add_argument("--json"); p.set_defaults(fn=cmd_check)
    p = sub.add_parser("solve"); p.add_argument("pattern"); p.add_argument("--graph"); p.add_argument("-o", "--out", required=True); p.set_defaults(fn=cmd_solve)
    p = sub.add_parser("export"); p.add_argument("pattern"); p.add_argument("--graph"); p.add_argument("-o", "--out", required=True); p.add_argument("--profile"); p.set_defaults(fn=cmd_export)
    p = sub.add_parser("pipeline"); p.add_argument("pattern"); p.add_argument("-o", "--out", required=True); p.add_argument("--config"); p.set_defaults(fn=cmd_pipeline)
    p = sub.add_parser("text"); p.add_argument("pattern"); p.add_argument("--graph"); p.add_argument("--compact", action="store_true"); p.set_defaults(fn=cmd_text)
    p = sub.add_parser("selftest"); p.set_defaults(fn=cmd_selftest)
    p = sub.add_parser("band-record", help="store a straight waistband's height and pivot")
    p.add_argument("pattern")
    p.add_argument("-o", "--out", required=True)
    p.set_defaults(fn=cmd_band_record)
    p = sub.add_parser("band-receive", help="apply the known origin of a small waistband grade")
    p.add_argument("pattern")
    p.add_argument("--operation", choices=("authorized", "substitution"), required=True)
    p.add_argument("--record")
    p.add_argument("--body")
    p.add_argument("-o", "--out", required=True)
    p.set_defaults(fn=cmd_band_receive)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
