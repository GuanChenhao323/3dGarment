"""Restore types, donor addresses and values on the same autonomous drawings."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations, solve
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

PLAN = Path("docs/peer-fields.md")
LOCK = "dcfb201bda6c9b4c7f7e695306535bd3ead23cecec88246c22d284fe06da9eb5"


def restore(a, b, mask):
    if pair(*a[1:3]) != pair(*b[1:3]):
        raise ValueError("Unpaired addresses")
    if a[0] != b[0]:
        return a if mask & 1 else b
    if a[0] == "seam_equal":
        if a != b:
            raise ValueError("Unnormalized equality")
        return a
    z = a if mask & 2 else b
    return [*z[:3], a[3] if mask & 4 else b[3]]


def intervene(text, item, old):
    choices = {}
    solutions = {}
    if old["owners"]:
        existing = {k: operations(item, k) for k in ("equal", "procedure", "emitted")}
        existing.update({k: v["operations"] for k, v in old["solutions"].items()})
        known = {compact(v): k for k, v in existing.items()}
        own = existing["emitted"]
        p = None
        for j, owner in old["owners"].items():
            peer = existing[owner]
            row = []
            for mask in range(8):
                ops = [restore(a, b, mask) for a, b in zip(own, peer, strict=True)]
                key = compact(ops)
                if key not in known:
                    if p is None:
                        p = parse_output(text, "program")[0]
                    name = f"mix_{len(solutions)}"
                    known[key] = name
                    solutions[name] = solve(p, ops)
                row.append(known[key])
            if row[0] != owner or row[-1] != "emitted":
                raise ValueError("Changed intervention endpoints")
            choices[j] = row
    return {"choices": choices, "solutions": solutions}


def run(val, draw, peers, first):
    locked(val / "graded.json", DEVELOPMENT)
    meta, idx = inputs(peers, "all", "paired_program_peers")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    if (
        digest(peers / "all/done.json") != LOCK
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Changed peer cohort")
    cases, texts, _ = answers(val.parent / "paired", val, False)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "peer": LOCK,
        "plan": digest(PLAN),
        "helpers": {
            **meta["helpers"],
            **signature(("paired_program_peers", "project_stitch_addresses")),
        },
    }

    def evaluate(i, name):
        item = checked(draw, df, i)
        q = checked(peers, idx, i)
        if q["input"] != df[name] or item["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Wrong recipient")
        return {
            "input": idx[name],
            **intervene(texts["program"][i - 1], item["drawings"]["program"], q),
        }

    rows = archive(peers / "fields", stamp, first, evaluate)
    print("additional solves", sum(len(r["solutions"]) for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "peers"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
