"""Seal role predictions from generated topology before target assignment."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_rooted_reader import PLAN, Sewing, decide, load
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW, archive
from predict_stitch_program import digest
from project_stitch_addresses import ARMS, answers
from seam_fragments import signature

from sewable.gen.stitch_program import expand

BANK = "7ea845a47c10e8f3776c9d79e648815d9e0c8ad2dcc47baf6c962d30f44215a5"


def predict(obj, bank):
    graph = {
        "meta": {"n_panels": len(obj["panels"]), "n_stitches": len(obj["stitches"])},
        "panels": [
            {"name": p["name"], "edges": [0] * len(p["edges"])} for p in obj["panels"]
        ],
        "stitches": obj["stitches"],
    }
    keys = list(Sewing(graph).signatures())
    result = {"tied": [k[0][2] for k in keys]}
    for method in ("root", "words"):
        decisions = [decide(k, bank, method == "words") for k in keys]
        ops = expand(graph, [x for x, c in decisions])
        result[method] = {
            "levels": [c for x, c in decisions],
            "ops": sorted(ops, key=lambda r: pair(*r[1:3])),
        }
    return result


def run(val, draw, root, first):
    paired = val.parent / "paired"
    cases, texts, seal = answers(paired, val, False)
    if (
        seal != DEVELOPMENT
        or digest(draw / "all/done.json") != DRAW
        or digest(root / "rooted_reader/all/done.json") != BANK
    ):
        raise ValueError("Unexpected inputs")
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    bank = load(paired, root)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "draw": DRAW,
        "seal": seal,
        "bank": BANK,
        "helpers": signature(
            (
                "paired_program_peers",
                "fit_rooted_reader",
                "fit_stitch_address_table",
                "project_stitch_addresses",
                "draw_port_stream",
            )
        ),
        "engine": digest(Path("sewable/gen/stitch_program.py")),
    }

    def one(i, name):
        d = checked(draw, idx, i)
        if cases[i - 1]["design_id"] != d["design"]:
            raise ValueError("Mismatched designs")
        preds = {}
        for k in ARMS:
            item = d["drawings"][k]
            preds[k] = (
                None
                if "invalid" in item
                else predict(json.loads(texts[k][i - 1]), bank)
            )
        return {"input": idx[name], "readers": preds}

    out = root / "rooted_predictions"
    rows = archive(out, stamp, first, one)
    for k in ARMS:
        vals = [r["readers"][k] for r in rows if r["readers"][k]]
        print(
            k,
            len(vals),
            sum(len(v["tied"]) for v in vals),
            sum(sum(v["tied"]) for v in vals),
        )
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
