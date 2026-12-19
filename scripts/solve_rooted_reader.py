"""Project the sealed anonymous graph votes on both independent 8B drafts."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_rooted_reader import PRED
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW, archive, solve
from predict_stitch_program import digest
from project_agreed_values import get
from project_stitch_addresses import ARMS, answers
from score_stitch_program import parse_output
from seam_fragments import signature

SPEC = Path("docs/rooted-solve.md")


def project(text, item, pred, arm):
    if pred is None:
        if "invalid" not in item:
            raise ValueError("Unexpected rejection")
        return {"use": "rejected"}
    ops = pred["root"]["ops"]
    for m in item["variants"]:
        if get(item, m)["operations"] == ops:
            return {"use": m}
    return {"use": "new", "solution": solve(parse_output(text, arm)[0], ops)}


def run(val, draw, root, first):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    pred = root / "rooted_predictions"
    if (
        seal != DEVELOPMENT
        or digest(draw / "all/done.json") != DRAW
        or digest(pred / "all/done.json") != PRED
    ):
        raise ValueError("Unexpected predictions")
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    _, pf = inputs(pred, "all", "predict_rooted_reader")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "draw": DRAW,
        "seal": seal,
        "reader": PRED,
        "helpers": signature(
            (
                "paired_program_peers",
                "solve_local_seam_graph",
                "score_stitch_program",
                "project_stitch_addresses",
                "draw_port_stream",
                "project_agreed_values",
            )
        ),
    }

    def one(i, name):
        d = checked(draw, idx, i)
        rec = checked(pred, pf, i)
        if cases[i - 1]["design_id"] != d["design"] or rec["input"] != idx[name]:
            raise ValueError("Mismatched designs")
        return {
            "input": [idx[name], pf[name]],
            **{
                a: project(texts[a][i - 1], d["drawings"][a], rec["readers"][a], a)
                for a in ARMS
            },
        }

    out = root / "rooted_solve"
    rows = archive(out, stamp, first, one)
    for a in ARMS:
        print(
            a,
            "new",
            sum(r[a]["use"] == "new" for r in rows),
            "failed",
            sum(
                r[a].get("solution", {}).get("status") == "solver_failed" for r in rows
            ),
        )
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
