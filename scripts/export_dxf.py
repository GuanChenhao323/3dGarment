#!/usr/bin/env python
"""Compile a pattern to ASTM D6673 DXF and write a SewCheck report next to it.

    python scripts/export_dxf.py PATTERN.pattern.json [--constraints G.constraints.json] [--profile configs/compile_default.yaml]
                                 [--check-config configs/check_default.yaml] [--out OUT.dxf] [--nest] [--no-check]

Accepts our gslm-lite JSON or a GarmentCode *_specification.json. Without --constraints the seam relations are
derived from the stitch list (provenance 'derived'). Exit code 0 when SPR and T3 pass.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sewable.core import ConstraintGraph, Pattern, load_garmentcode  # noqa: E402
from sewable.compile import CompileProfile, compile_pattern, write_dxf  # noqa: E402
from sewable.check import CheckConfig, check_pattern  # noqa: E402


def _load_pattern(path: str) -> Pattern:
    d = json.loads(Path(path).read_text())
    if d.get("format") == "gslm-lite":
        return Pattern.from_json(d)
    return load_garmentcode(d, name=Path(path).stem.replace("_specification", ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pattern")
    ap.add_argument("--constraints")
    ap.add_argument("--profile")
    ap.add_argument("--check-config")
    ap.add_argument("--out")
    ap.add_argument("--nest", action="store_true", help="run the T4 nesting diagnostic")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args(argv)

    pattern = _load_pattern(a.pattern)
    graph = ConstraintGraph.load(a.constraints) if a.constraints else None
    profile = CompileProfile.from_yaml(a.profile) if a.profile else CompileProfile()
    compiled = compile_pattern(pattern, graph, profile)
    out = Path(a.out or Path(a.pattern).with_suffix("").with_suffix(".dxf"))
    meta = write_dxf(compiled, out)
    compiled.graph.save(out.with_suffix(".constraints.json"))
    print(f"wrote {out} ({len(meta['blocks'])} pieces), derived graph -> {out.with_suffix('.constraints.json')}")
    for w in compiled.warnings:
        print("warning:", w)
    if a.no_check:
        return 0
    cfg = CheckConfig.from_yaml(a.check_config) if a.check_config else CheckConfig()
    cfg.run_nesting = bool(a.nest)
    rep = check_pattern(pattern, graph if graph is not None else compiled.graph, cfg, compiled=compiled, dxf_path=str(out))
    rep.save(out.with_suffix(".report.json"))
    print(rep)
    return 0 if rep.spr() and rep.passed("T3") else 1


if __name__ == "__main__":
    sys.exit(main())
