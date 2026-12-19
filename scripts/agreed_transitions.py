"""Separate request changes, directed geometry and assignment on the sealed exchange."""

import argparse
from collections import Counter
from pathlib import Path

from agreed_uncertainty import GRADE
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_agreed_values import reason
from predict_stitch_program import digest
from shared_targets import GROUPS, scope, strict


def instruction(v):
    return bool(v and v["amount"])


def fixed(v):
    return bool(instruction(v) and v["length"] and v["own"])


def count(targets):
    result = []
    for group in GROUPS:
        for subset in ("all", "changed", "unchanged"):
            g = [
                v
                for v in targets
                if scope(v, group)
                and (subset == "all" or (subset == "changed") == v["changed"])
            ]
            for a, b in (("X", "P"), ("P", "X")):
                changes = [t for t in g if strict(t[a]) and not strict(t[b])]
                fails = Counter(reason(t[b]) for t in changes)
                result.append(
                    {
                        "group": group,
                        "subset": subset,
                        "winner": a,
                        "n": len(g),
                        "instruction_wins": sum(
                            instruction(t[a]) and not instruction(t[b]) for t in g
                        ),
                        "fixed_wins": sum(fixed(t[a]) and not fixed(t[b]) for t in g),
                        "strict_wins": len(changes),
                        **{
                            k: fails[k]
                            for k in ("instruction", "fixed_length", "mapping", "own")
                        },
                    }
                )
    return result


def run(root, published):
    src = root / "grade_agreed_values"
    if digest(src / "all/done.json") != GRADE:
        raise ValueError("Wrong study")
    _, index = inputs(src, "all", "grade_agreed_values")
    targets = [t for i in range(1, 501) for t in checked(src, index, i)["targets"]]
    if any(
        bool(t["P"]) != bool(t["X"])
        or (not t["changed"] and instruction(t["P"]) != instruction(t["X"]))
        for t in targets
    ):
        raise ValueError("Inconsistent proposal")
    data = render(count(targets))
    path = root / "agreed_transitions/all/agreed_transitions.csv"
    if not published and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes() != data or (
        published and data != Path("reports", path.name).read_bytes()
    ):
        raise ValueError("Changed counts")
    print(digest(path))
    print(path.read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
