"""Choose between two executable drawings using only their sealed motion budgets."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_program_peers import archive
from predict_stitch_program import digest
from seam_fragments import signature
from select_paired_redraft import choose

PICKS = "996dda8cef1f6f5cfa4e180ef7d351e8cd8aec4b944743d4ee4bafcfd4a26d6f"
PLAN = Path("docs/redraft-ties.md")
POLICIES = {"lookup": "P", "native": "E"}


def decide(states):
    choices = choose(states)
    flags = {}
    for name, b in POLICIES.items():
        x, y = states["G"], states[b]
        order = "na"
        low = high = choices[name]
        if x["accepted"] and y["accepted"]:
            d = y["motion"] - x["motion"]
            order = "less" if d < 0 else "more" if d > 0 else "tie"
            low = b if d < 0 else "G"
            high = b if d > 0 else "G"
        choices[name + "_min"] = low
        choices[name + "_max"] = high
        flags[name] = [
            int(x["usable"]) + int(x["accepted"]),
            int(y["usable"]) + int(y["accepted"]),
            order,
        ]
    return {"choices": choices, "flags": flags}


def run(root, first):
    pick = root / "redraft_select"
    if digest(pick / "all/done.json") != PICKS:
        raise ValueError("Development choices only")
    _, idx = inputs(pick, "all", "select_paired_redraft")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "input": PICKS,
        "plan": digest(PLAN),
        "helpers": signature(
            (
                "select_paired_redraft",
                "paired_program_peers",
                "compare_vertex_transfer",
                "draw_port_stream",
            )
        ),
    }

    def evaluate(i, name):
        return {"input": idx[name], **decide(checked(pick, idx, i)["states"])}

    archive(root / "redraft_motion", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
