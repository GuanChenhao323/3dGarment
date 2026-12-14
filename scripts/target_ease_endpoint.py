"""Change only the internal solver target, retaining every predicted ease declaration."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_pair_readout import project
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def target(ops):
    return [[*op[:3], 0.0] if op[0] == "ease" else list(op) for op in ops]


def solve(x):
    if not x["owners"]:
        return {"status": "missing"}
    d = x["entries"][x["owners"]["program"]]
    draw = d["drawing"]
    if draw["status"] != "ok":
        return {"status": "rejected"}
    obj = draw["geometry"]
    ops = sorted(expand(obj, d["codes"]["predicted"]), key=lambda op: pair(*op[1:3]))
    aim = target(ops)
    if aim == ops:
        return {"status": "same"}
    p = parse_output(compact(obj), "geometry")[0]
    step = project({"endpoint": aim}, p)["endpoint"]
    return {"status": "changed", "aim": aim, "step": step}


def run(draw, out, first):
    xm, xf = inputs(draw, "all", "draw_planned_stitches")
    if not out.resolve().is_relative_to(Path.home().resolve()) or xm["small"]:
        raise ValueError("Wrong source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_port_stream",
                    "free_pair_readout",
                    "free_boundary_lengths",
                    "run_free_boundary",
                    "score_stitch_program",
                    "compare_visible_repairs",
                    "solve_local_seam_graph",
                )
            ),
            "draw": digest(draw / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "target_ease_endpoint")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            if checked(out, pilot, i)["input"] != xf[name]:
                raise ValueError("Pilot mismatch")
        else:
            row = {
                "rank": i,
                "source": stamp,
                "input": xf[name],
                "result": solve(checked(draw, xf, i)),
            }
            record_json(out / name, row)
        files[name] = digest(out / name)
        if i % 40 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
