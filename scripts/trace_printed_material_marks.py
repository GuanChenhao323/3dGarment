"""Read back cutter DXF marks and sewn material positions produced by the same constraint graph."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from native_stitch_indices import load_indexed_native, material_registrations
from probe_native_notch_registration import NOTCH_MM, coupon, measure

from sewable.compile import compile_pattern, read_dxf, write_dxf
from sewable.core.constraints import Constraint, ConstraintGraph


def declarations(short, excess, mode):
    long = short + excess
    a, b = ("short", 0), ("long", 0)
    graph = ConstraintGraph()
    if excess:
        graph.add(
            Constraint("ease", {"a": b, "b": a, "r_max": excess / short}, "configured")
        )
    else:
        graph.add(Constraint("seam_equal", {"a": a, "b": b}, "configured"))
    for start in (True, False):
        s = NOTCH_MM / short
        t = NOTCH_MM / long if mode == "marked" else s
        # The two panels traverse their sewing edges in opposite directions.
        fractions = {
            "a": b,
            "s": 1 - t if start else t,
            "b": a,
            "t": s if start else 1 - s,
        }
        graph.add(Constraint("notch_pair", fractions, "configured"))
    return graph


def cutter(spec, short, excess, mode, directory):
    pattern, _ = load_indexed_native(spec)
    graph = declarations(short, excess, mode)
    compiled = compile_pattern(pattern, graph)
    path = directory / "coupon.dxf"
    write_dxf(compiled, path)
    drawing = read_dxf(path)
    positions = {}
    for name, piece in compiled.pieces.items():
        marks = [
            q["xy"][0]
            for q in drawing["blocks"][piece.name]["points"]
            if q["layer"] == "4"
        ]
        if len(marks) != 2 or {m.pair_id for m in piece.notches} != {
            c.id for c in graph.by_type("notch_pair")
        }:
            raise ValueError(
                "Manufacturing output differs from the two declared notch pairs"
            )
        positions[name] = sorted(marks)
    expected = {
        k: [NOTCH_MM, l - NOTCH_MM]
        for k, l in (("short", short), ("long", short + excess))
    }
    errs = {k: (np.array(v) - expected[k]).tolist() for k, v in positions.items()}
    return graph, errs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cases = []
    for short in (180, 280):
        for excess in (0, 5, 15, 25):
            spec = coupon(short, excess, "whole")
            for mode in ("uniform", "marked"):
                with TemporaryDirectory() as tmp:
                    directory = Path(tmp)
                    graph, printed = cutter(spec, short, excess, mode, directory)
                    path = directory / "coupon_specification.json"
                    path.write_text(json.dumps(spec))
                    marks = material_registrations(spec, graph)
                    sewn = measure(path, short, excess, 1.0, marks)
                    np.testing.assert_allclose(
                        printed["long"], sewn["notch_errors_mm"], atol=0.00501, rtol=0
                    )
                    if mode == "marked":
                        np.testing.assert_allclose(list(printed.values()), 0, atol=1e-5)
                    cases.append(
                        {
                            "short_mm": short,
                            "excess_mm": excess,
                            "mode": mode,
                            "printed_error_mm": printed,
                            "sewn": sewn,
                        }
                    )
    with a.out.open("x") as f:
        json.dump(cases, f, indent=2)


if __name__ == "__main__":
    main()
