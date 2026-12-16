"""Exploratory decomposition of stable hits by independent parent residual."""

import argparse
import sys
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_edit_readback import ARMS
from plan_conditional_links import private


def summarize(rows):
    stable = [r for r in rows if r["status"] == "stable"]
    if len(rows) != 388 or len(stable) != 134 or sum(r["before"] for r in stable) != 50:
        raise ValueError("Require the archived parent population")
    table = []
    for before in (1, 0):
        for correct in (1, 0):
            g = [r for r in stable if r["before"] == before and r["correct"] == correct]
            stored = [r["methods"]["stored"]["hit"] for r in g]
            for method in ARMS:
                results = [r["methods"][method] for r in g]
                hits = [r["hit"] for r in results]
                table.append(
                    {
                        "before": before,
                        "correct": correct,
                        "method": method,
                        "n": len(g),
                        "floor": sum(r["floor"] for r in g),
                        "held": sum(r["hold"] for r in g),
                        "hit": sum(hits),
                        "full": sum(r["full"] for r in results),
                        "changed": sum(1 - r["same"] - r["failed"] for r in results),
                        "failed": sum(r["failed"] for r in results),
                        "stored_only": sum(
                            a > b for a, b in zip(stored, hits, strict=True)
                        ),
                        "other_only": sum(
                            b > a for a, b in zip(stored, hits, strict=True)
                        ),
                    }
                )
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--published", action="store_true")
    args = ap.parse_args()
    private(args.root)
    d = args.root / "readback_grade"
    _, files = inputs(d, "all", "grade_edit_readback")
    rows = [checked(d, files, i) for i in range(113, 501)]
    data = render(summarize(rows))
    if args.published:
        if Path("reports/edit_readback_parents.csv").read_bytes() != data:
            raise ValueError("Parent breakdown changed")
        print("verified", len(rows))
    else:
        sys.stdout.buffer.write(data)
