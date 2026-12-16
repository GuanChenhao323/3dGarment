"""Choose whole generated drawings before opening reference scores. No seam edits here."""

import argparse
from pathlib import Path

from activate_draft_ease import restore
from bound_paired_assignments import DRAW
from check_bound_signals import warn
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_by_draft import predictions
from solve_local_seam_graph import residual

CANDIDATES = {"native": ("program", "emitted"), "table": ("geometry", "procedure")}


def describe(text, arm, k, raw):
    try:
        p = parse_output(text, arm)[0]
    except ERRORS as exc:
        if raw != {"invalid": str(exc)}:
            raise ValueError("Different rejection") from exc
        return {"status": "generation_rejected"}
    entry = raw["variants"][k]
    if "owner" in entry:
        entry = raw["variants"][entry["owner"]]
    if entry["status"] != "ok":
        return {"status": entry["status"]}
    ops = entry["operations"]
    eq = [["seam_equal", *o[1:3]] for o in ops]
    q = restore(p, entry)
    return {
        "status": "ok",
        "bound": int(bool(warn(p, ops))),
        "equal": int(bool(warn(p, eq))),
        "maximum": max((residual(p, op) for op in ops), default=0.0),
        "post": sum(int(residual(q, op) > 3) for op in ops),
    }


def choose(native, table):
    # If both fail, retain the failed native outcome. Ties favor the native candidate.
    ready = native["status"] == "ok"
    alternative = table["status"] == "ok"
    decisions = {"fallback": int(not ready and alternative)}
    for k in ("bound", "equal", "maximum", "post"):
        decisions[k] = int(alternative and (not ready or table[k] < native[k]))
    return decisions


def run(validation, draw, head, first):
    out = head / "choose_free"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Wrong study")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    data, text = predictions(validation)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "draw": DRAW,
            "helpers": signature(
                (
                    "select_by_draft",
                    "refine_seam_steps",
                    "score_stitch_program",
                    "activate_draft_ease",
                    "check_bound_signals",
                    "bound_free_seams",
                    "project_stitch_addresses",
                    "solve_local_seam_graph",
                    "repair_rectangular_panels",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "choose_free_drawing")[1]
    saved = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        raw = checked(draw, df, i)
        if raw["design"] != data["cases"][i - 1]["design_id"]:
            raise ValueError("Order changed")
        src = {
            m: describe(text[a][i - 1], a, k, raw["drawings"][a])
            for m, (a, k) in CANDIDATES.items()
        }
        row = {
            "rank": i,
            "input": df[name],
            "source": h,
            "candidates": src,
            "choices": choose(**src),
        }
        if pilot and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
