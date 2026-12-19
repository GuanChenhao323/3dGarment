"""Post hoc check on common recipients of the two role changes."""

import argparse
import csv
import sys
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_stitch_program import digest

LOCK = "d63a583f184ad23671ec4acd0cc01efc2aa3957703c61888cd6bc52dab1aeb12"


def changes(seq):
    def gains(a, b, m):
        return {i for i, s in enumerate(seq) if s[a][m] > s[b][m]}

    for m in ("joint", "verified", "full_rule", "t2", "t1_fail"):
        g = gains("C", "G", m)
        p = gains("E", "P", m)
        both = g & p
        yield {
            "metric": m,
            "geometry_higher": len(g),
            "program_higher": len(p),
            "shared": len(both),
            "union": len(g | p),
            "both_lookups_verified": sum(
                int(seq[i]["G"]["verified"] and seq[i]["P"]["verified"]) for i in both
            ),
            "shared_lower": len(gains("G", "C", m) & gains("P", "E", m)),
        }


def run(path):
    if digest(path / "all/done.json") != LOCK:
        raise ValueError("Different comparison")
    _, idx = inputs(path, "all", "grade_continued_roles")
    seq = [checked(path, idx, i)["scores"] for i in range(1, 501)]
    rows = list(changes(seq))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    run(parser.parse_args().path)
