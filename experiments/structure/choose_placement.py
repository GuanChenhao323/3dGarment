"""Pick an entire pre-solved drawing from two predictions without labels."""

import argparse
from pathlib import Path

from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import read, record_json
from score_stitch_program import parse_output
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

RULES = ("program", "mode", "equal")


def flags(entry):
    result = {k: {"satisfied": False, "clean": False} for k in RULES}
    if entry["drawing"]["status"] != "ok":
        return result
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    for k in RULES:
        sol = entry["solutions"][k]
        if sol["status"] != "ok":
            continue
        q = restore(p, **sol["step"])
        ops = expand(obj, entry["rules"][k])
        if ops and all(residual(q, o) <= 3 for o in ops):
            result[k] = {"satisfied": True, "clean": not bool(failures(q))}
    return result


def immutable(entry):
    obj = entry["drawing"]["geometry"]
    return {
        **obj,
        "panels": [{k: v for k, v in p.items() if k != "verts"} for p in obj["panels"]],
    }, entry["rules"]


def choose(a, b):
    return int(not a["satisfied"] and b["clean"])


def choices(free, direct):
    if all(x["drawing"]["status"] == "ok" for x in (free, direct)) and immutable(
        free
    ) != immutable(direct):
        raise ValueError("Only coordinates may differ")
    f, d = flags(free), flags(direct)
    result = {k: choose(f[k], d[k]) for k in RULES}
    result["reverse"] = 1 - choose(d["program"], f["program"])
    return result


def select(free, direct, rule="program"):
    chosen = choices(free, direct)[rule]
    entry = (free, direct)[chosen]
    return {"method": ("free", "direct")[chosen], "rule": rule, "entry": entry}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("free", "direct", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rule", choices=RULES, default="program")
    args = parser.parse_args()
    if (
        not args.out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or args.out.exists()
    ):
        raise ValueError("Use a new private output file")
    record_json(args.out, select(read(args.free), read(args.direct), args.rule))
