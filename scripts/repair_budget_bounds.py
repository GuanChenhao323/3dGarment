"""Necessary vertex displacement under fixed mirror matches and straight equal seams.

The bound applies to the frozen, decoded solver problem with its chosen mirror
correspondences. A value below budget leaves feasibility undecided.
"""
import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np

from sewable.core.geometry import Line
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig
from sewable.solver.variables import VarIndex


def bounds(pattern, graph, tol):
    index = VarIndex(pattern, graph)
    positions = index.read_full(pattern)
    worst_mirror = (0.0, None)
    for mirror in index.mirrors.values():
        if not mirror.eliminated:
            continue
        for dest, source in mirror.pairs:
            reflected = mirror.R @ positions[source] + mirror.t
            # An isometry preserves displacement. Two movable points can
            # close a gap d by at most twice the largest point displacement.
            lower = float(np.linalg.norm(positions[dest] - reflected)) / 2
            if lower > worst_mirror[0]:
                worst_mirror = (lower, [mirror.cid, index.slots[dest], index.slots[source]])

    worst_line = (0.0, None)
    for c in graph.by_type("seam_equal"):
        if c.soft:
            continue
        a = pattern.edge(tuple(c.args["a"]))
        b = pattern.edge(tuple(c.args["b"]))
        if isinstance(a, Line) and isinstance(b, Line):
            # Each segment length changes by at most twice its endpoint budget.
            lower = max(0.0, abs(a.length() - b.length()) - tol) / 4
            if lower > worst_line[0]:
                worst_line = (lower, c.id)
    return {"mirror_mm": worst_mirror[0], "mirror_witness": worst_mirror[1],
            "equal_line_mm": worst_line[0], "equal_line_witness": worst_line[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--limit", default=500, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cfg = SolverConfig()
    with args.records.open() as stream, args.out.open("x") as out:
        for r in map(json.loads, islice(stream, args.limit)):
            p, g, probs = text_to_pattern(r["messages"][-1]["content"][0]["text"],
                                          geometry_text=r["geometry_text"])
            if schema_violations(probs):
                raise ValueError((r["id"], probs))
            result = bounds(p, g, cfg.tol_mm)
            print(json.dumps({"id": r["id"], **result}), file=out)


if __name__ == "__main__":
    main()
