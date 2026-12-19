"""Post hoc transitions in whole panel sets after exact-cover generation."""

import argparse
import csv
import sys
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from predict_stitch_program import digest

LOCK = "6a05066195cd82ed44c649cc551f5e18460125cd6825550ea081afb2e8056d2e"


def transitions(rows):
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if len(group) != n:
            raise ValueError("Missing design")
        for before, after in ((0, 0), (0, 1), (1, 0), (1, 1)):
            subset = [
                r
                for r in group
                if r["roster"]["base_typed"]["final"] == before
                and r["roster"]["typed"]["final"] == after
            ]
            prior = [r["scores"]["base_typed"] for r in subset]
            now = [r["scores"]["typed"] for r in subset]
            if any(not s["panels"] for s in now if after):
                raise ValueError("Named panels agree but total differs")
            yield {
                "support": tag,
                "original_set": before,
                "balanced_set": after,
                "n": len(subset),
                "old_both_counts": sum(s["both"] for s in prior),
                "new_both_counts": sum(s["both"] for s in now),
                "old_graph": sum(s["incidence"] for s in prior),
                "new_graph": sum(s["incidence"] for s in now),
                "gained": sum(
                    a["incidence"] > b["incidence"]
                    for a, b in zip(now, prior, strict=True)
                ),
                "lost": sum(
                    a["incidence"] < b["incidence"]
                    for a, b in zip(now, prior, strict=True)
                ),
                "old_full": sum(s["full"] for s in prior),
                "new_full": sum(s["full"] for s in now),
            }


def run(path):
    if digest(path / "all/done.json") != LOCK:
        raise ValueError("Unrecognized evaluation")
    _, files = inputs(path, "all", "grade_panel_rebalance")
    result = list(transitions([checked(path, files, i) for i in range(1, 501)]))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    run(**vars(p.parse_args()))
