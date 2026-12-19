"""How many complete programs can any per-bundle choice supply on fixed addresses?"""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from predict_stitch_program import digest
from repeat_typed_grade import ALL

STAMP = "a24e1ab1603d3a4afdab4cb17d534aed81edd6c7ee46bd159ac5be01b1bbf2bf"


def bounds(r):
    base = r["original"]
    if not all(
        z["valid"]
        and z["complete"] == base["complete"]
        and z["plain_hits"] == base["plain_hits"]
        and z["matched"] == base["matched"]
        and z["full_rule"] == int(z["complete"] and z["hits"] == z["matched"])
        for z in r.values()
    ):
        raise ValueError("Incompatible archive")
    best = base["hits"] + r["always"]["three_positive"]
    if not max(z["hits"] for z in r.values()) <= best <= base["matched"]:
        raise ValueError("Infeasible sum")
    return {
        "complete": base["complete"],
        "baseline": base["full_rule"],
        "best": int(base["complete"] and best == base["matched"]),
        "loss": r["length"]["three_loss"],
        "gain": r["length"]["three_gain"],
        "verify": r["length"]["verified_gain"],
        "bad": r["length"]["three_worse"],
        "good": r["length"]["three_better"],
    }


def run(root):
    path = root / "permission_summary"
    if digest(path / "all/done.json") != STAMP:
        raise ValueError("Changed archive")
    _, f = inputs(path, "all", "report_permission_vote")
    rows = [checked(path, f, i) for i in range(1, 501)]
    for tag, n in SUPPORT.items():
        g = [
            [bounds(r["runs"][s]) for s in ALL] for r in rows if tag == "all" or r[tag]
        ]
        if len(g) != n:
            raise ValueError("Unexpected cohort")
        print(tag, "(observations, distinct designs)")
        for k in g[0][0]:
            v = [sum(r[k] for r in group) for group in g]
            print(k, sum(v), sum(x > 0 for x in v))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(**vars(parser.parse_args()))
