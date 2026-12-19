"""Blind Geometry projections using exactly the Program numerical controls."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_contour_amounts import load_fit
from paired_program_peers import DEVELOPMENT, DRAW, archive, solve
from predict_stitch_program import digest
from project_contour_amounts import FIT, choose
from project_stitch_addresses import answers
from reserve_receiver_error import impose, refine
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature

SPEC = Path("docs/symmetric-execution.md")
NAMES = ("direct", "direct_tight", "contour", "contour_tight")


def original(item):
    v = item["variants"]["procedure"]
    if "owner" in v:
        v = item["variants"][v["owner"]]
    if v["status"] != "ok":
        raise ValueError("Unexpected original failure")
    return v


def tighten(p, s):
    if s["status"] == "solver_failed":
        return None, "solver_failed"
    q = impose(p, s["vertices"])
    if abs(displacement(p, q) - s["motion"]) > 1e-7:
        raise ValueError("Wrong starting motion")
    return refine(p, q, s["operations"], "tight")


def project(item, text, bank, pilot):
    if "invalid" in item:
        return {"rejected": True, "solutions": {}, "owners": {}, "notes": {}}
    obj = json.loads(text)
    if "relations" in obj:
        raise ValueError("Expected an independent geometry drawing")
    p = parse_output(text, "geometry")[0]
    base = original(item)
    ops = base["operations"]
    if pilot and solve(p, ops) != base:
        raise ValueError("Different pilot solve")
    choices, used = choose(p, obj, ops, bank)
    new = choices["contour"]
    if [x[:3] for x in new] != [x[:3] for x in ops]:
        raise ValueError("Different address or role")
    solutions = {}
    owners = {"direct": "direct"}
    notes = {}
    for k, values in (("direct", ops), ("contour", new)):
        if k == "contour" and values == ops:
            owners[k] = "direct"
            owners[k + "_tight"] = owners["direct_tight"]
            notes[k] = notes["direct"]
            continue
        s = base
        if k == "contour":
            s = solutions[k] = solve(p, values)
            owners[k] = k
        t = k + "_tight"
        u, notes[k] = tighten(p, s)
        owners[t] = k if u is None else t
        if u is not None:
            solutions[t] = u
    return {
        "rejected": False,
        "solutions": solutions,
        "owners": owners,
        "notes": notes,
        "backoff": used,
    }


def source(val, draw, root):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if (
        seal != DEVELOPMENT
        or digest(draw / "all/done.json") != DRAW
        or digest(root / "fit/all/done.json") != FIT
    ):
        raise ValueError("Changed study")
    return cases, texts["geometry"], inputs(draw, "all", "project_stitch_addresses")[1]


def run(val, draw, root, first):
    cases, texts, index = source(val, draw, root)
    bank = load_fit(root)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "draw": DRAW,
        "validation": DEVELOPMENT,
        "bank": FIT,
        "helpers": signature(
            (
                "project_stitch_addresses",
                "paired_program_peers",
                "fit_contour_amounts",
                "project_contour_amounts",
                "reserve_receiver_error",
                "refine_generated_ease",
                "guard_cut_geometry",
                "score_stitch_program",
                "score_coupled_images",
                "solve_local_seam_graph",
                "direct_gather_mode",
                "predict_stitch_program",
            )
        ),
        "codec": digest(Path("sewable/gen/stitch_program.py")),
    }

    def evaluate(i, name):
        d = checked(draw, index, i)
        if d["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Different design")
        return {
            "input": index[name],
            **project(d["drawings"]["geometry"], texts[i - 1], bank, i <= 8),
        }

    out = root / "geometry_control"
    rows = archive(out, stamp, first, evaluate)
    print(
        "rejected, extra projections",
        sum(r["rejected"] for r in rows),
        sum(len(r["solutions"]) for r in rows),
    )
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("val", "draw", "root"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
