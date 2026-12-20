"""Swap scalar estimates on sealed commands without changing endpoint decisions."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_contour_amounts import load_fit
from paired_program_peers import DEVELOPMENT, DRAW, archive, operations
from predict_stitch_program import digest
from project_contour_amounts import FIT, READERS, choose
from project_stitch_addresses import ARMS, answers
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import expand

PLAN = Path("docs/cycle-amounts.md")
SHAPE = "26f047e826b499e42fb6d669e91beaa80c0c79fc1c5dbdda7a2dceb94acbc503"
METHODS = {
    "geometry": ("graph", "shape", "procedure"),
    "program": ("graph", "shape", "procedure", "emitted"),
}


def crossed(text, arm, item, pred, bank):
    if pred is None:
        if "invalid" not in item:
            raise ValueError("Wrong rejection")
        return None
    obj = json.loads(text)
    obj.pop("relations", None)
    pattern = parse_output(text, arm)[0]
    out = {}
    for m in METHODS[arm]:
        ops = (
            sorted(expand(obj, pred[m]), key=lambda t: pair(*t[1:3]))
            if m in pred
            else operations(item, m)
        )
        values, _ = choose(pattern, obj, ops, bank)
        for k in READERS:
            if [x[:3] for x in ops] != [x[:3] for x in values[k]]:
                raise ValueError("Changed decision")
        out[m] = {"original": ops, **values}
    return out


def run(val, draw, amounts, root, first):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    pred = root / "shape_predictions"
    if (
        seal != DEVELOPMENT
        or digest(draw / "all/done.json") != DRAW
        or digest(pred / "all/done.json") != SHAPE
        or digest(amounts / "fit/all/done.json") != FIT
    ):
        raise ValueError("Unexpected inputs")
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    _, pf = inputs(pred, "all", "predict_cycle_shape")
    bank = load_fit(amounts)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "base": SHAPE,
        "bank": FIT,
        "draw": DRAW,
        "development": seal,
        "codec": digest(Path("sewable/gen/stitch_program.py")),
        "helpers": signature(
            (
                "paired_program_peers",
                "project_stitch_addresses",
                "project_contour_amounts",
                "fit_contour_amounts",
                "score_stitch_program",
                "predict_cycle_shape",
                "draw_port_stream",
            )
        ),
    }

    def one(i, name):
        d = checked(draw, idx, i)
        p = checked(pred, pf, i)
        if (
            p["input"] != idx[name]
            or p["design"] != d["design"]
            or cases[i - 1]["design_id"] != d["design"]
        ):
            raise ValueError("Different cases")
        return {
            "input": [idx[name], pf[name]],
            **{
                a: crossed(texts[a][i - 1], a, d["drawings"][a], p["pred"][a], bank)
                for a in ARMS
            },
        }

    out = root / "cycle_amounts"
    rows = archive(out, stamp, first, one)
    print({a: sum(r[a] is not None for r in rows) for a in ARMS})
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "amounts", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
