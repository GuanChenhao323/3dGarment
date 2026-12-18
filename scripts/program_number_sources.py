"""Collect pure prediction-side alternatives for every emitted numerical request."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_program_peers import LOCK
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations
from predict_stitch_program import digest
from project_stitch_addresses import answers
from read_paired_amounts import proposals
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

PLAN = Path("docs/program-number-support.md")


def candidates(raw, measured, lookups, peers):
    out = {}
    for j, op in enumerate(raw):
        k = compact(pair(*op[1:3]))
        if k in out or op[:3] != measured[j][:3]:
            raise ValueError("Changed role")
        if op[0] == "seam_equal":
            out[k] = {"op": op}
            continue
        options = {"own": op[3], "ratio": measured[j][3]}
        if op[0] == "gather":
            options["floor"] = 1.1
        for source, ops in lookups.items():
            if ops[j][:3] == op[:3]:
                options[source] = ops[j][3]
        same = {x[3] for x in raw if x[0] == op[0]}
        other = {v[j][3] for v in peers if v[j][:3] == op[:3]}
        out[k] = {
            "op": op,
            "local": options,
            "drawing": sorted(same),
            "peer": sorted(other),
        }
    return out


def run(val, draw, root, first):
    locked(val / "graded.json", DEVELOPMENT)
    meta, f = inputs(root, "all", "paired_program_peers")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    if digest(root / "all/done.json") != LOCK or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Changed drawing archive")
    cases, texts, _ = answers(val.parent / "paired", val, False)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "peer": LOCK,
        "draw": DRAW,
        "plan": digest(PLAN),
        "helpers": {
            **meta["helpers"],
            **signature(
                ("grade_program_peers", "read_paired_amounts", "paired_program_peers")
            ),
        },
    }

    def evaluate(i, name):
        d = checked(draw, df, i)
        p = checked(root, f, i)
        if p["input"] != df[name] or d["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Wrong design")
        item = d["drawings"]["program"]
        options = {}
        if "invalid" not in item:
            pattern, ops, _ = parse_output(texts["program"][i - 1], "program")
            if ops != operations(item, "emitted"):
                raise ValueError("Changed predictions")
            look = {k: operations(item, k) for k in ("length", "procedure")}
            other = [
                p["solutions"][k]["operations"]
                if k in p["solutions"]
                else operations(item, k)
                for k in sorted(set(p["owners"].values()))
            ]
            options = candidates(ops, proposals(pattern, ops)["typed"], look, other)
        return {"input": [df[name], f[name]], "options": options}

    archive(root / "numbers", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
