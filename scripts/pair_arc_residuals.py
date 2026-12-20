"""Localize changes in generated mismatch and reference success to identical designs."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_arc_selection import DECISIONS
from paired_program_peers import archive
from predict_stitch_program import digest
from seam_fragments import signature

SCORE = "a872694da2e05f0ee67da29b87343dd6bfe6273062c637fc36721596a9bb8cb6"


def compare(r):
    a, b = [np.array(r["errors"][m]) for m in ("interval", "contact")]
    if (
        not len(a)
        or len(a) != len(b)
        or ((b > 3) & (b > a + 1e-9)).any()
        or ((a <= 3) & (a != b)).any()
    ):
        raise ValueError("Missed feasible first action")
    u, v = [r["scores"][m] for m in ("interval", "contact")]
    return {
        "n": len(a),
        "before": int(sum(a <= 3)),
        "after": int(sum(b <= 3)),
        "max_a": float(a.max()),
        "max_b": float(b.max()),
        "improved": int(a.max() > b.max() + 1e-9),
        "eligible": r["eligible"],
        "nonmodal": r["nonmodal"],
        "correct_a": u["correct"],
        "correct_b": v["correct"],
        "first": u["sewn"],
        "selected": v["sewn"],
    }


def tables(rows):
    totals = []
    moves = []
    for name, n in (("all", 317), ("eligible", 65), ("nonmodal_eligible", 48)):
        g = [
            r["data"]
            for r in rows
            if r["data"]
            and (
                name == "all"
                or r["data"]["eligible"]
                and (name == "eligible" or r["data"]["nonmodal"])
            )
        ]
        if len(g) != n:
            raise ValueError("Denominator")
        for label, items in (
            ("all", g),
            ("lower_max", [r for r in g if r["improved"]]),
            ("same_max", [r for r in g if not r["improved"]]),
        ):
            totals.append(
                {
                    "subset": name,
                    "change": label,
                    "designs": len(items),
                    **{
                        k: sum(r[k] for r in items)
                        for k in (
                            "n",
                            "before",
                            "after",
                            "correct_a",
                            "correct_b",
                            "first",
                            "selected",
                        )
                    },
                    "median_a": round(float(np.median([r["max_a"] for r in items])), 5)
                    if items
                    else "",
                    "median_b": round(float(np.median([r["max_b"] for r in items])), 5)
                    if items
                    else "",
                }
            )
        if name == "all":
            continue
        events = Counter(
            (
                int(r["after"] > r["before"]),
                int(np.sign(r["correct_b"] - r["correct_a"])),
            )
            for r in g
        )
        for inc in (0, 1):
            moves.append(
                {
                    "subset": name,
                    "more_self_consistent_groups": inc,
                    "more_correct": events[inc, 1],
                    "equal_correct": events[inc, 0],
                    "fewer_correct": events[inc, -1],
                }
            )
    return {"arcpaired_summary.csv": totals, "arcpaired_changes.csv": moves}


def run(root, first, published):
    prev = root / "arc_contact_scores"
    path = root / "arc_contact_pairs"
    if digest(prev / "all/done.json") != SCORE:
        raise ValueError("Changed scores")
    m, idx = inputs(prev, "all", "grade_arc_selection")
    if m["sources"][0][2] != DECISIONS:
        raise ValueError("Different proposals")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "scores": SCORE,
        "helpers": signature(
            ("grade_arc_selection", "paired_program_peers", "draw_port_stream")
        ),
    }

    def one(i, name):
        r = checked(prev, idx, i)
        return {"input": idx[name], "data": compare(r) if r["groups"] else None}

    if published:
        record, of = inputs(path, "all", Path(__file__).stem)
        rows = [one(i, f"case_{i:03d}.json") for i in range(1, 501)]
        if stamp != record or any(
            r["data"] != checked(path, of, i)["data"] for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Changed archive")
        for k, v in tables(rows).items():
            if (
                render(v) != (path / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced paired arc transitions")
        return
    archive(path, stamp, first, one, tables)
    folder = path / ("first" if first else "all")
    for f in sorted(folder.glob("*.csv")):
        print(f.name, digest(f))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
