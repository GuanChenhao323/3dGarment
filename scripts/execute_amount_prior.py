"""Execute the already sealed marginal amount control on the original drawings."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_reachable_amounts import PRED
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations, solve
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

PLAN = Path("docs/amount-prior-execution.md")


def replace_values(ops, pred):
    new = []
    count = 0
    for op in ops:
        if op[0] == "seam_equal":
            new.append(op)
            continue
        v = pred[compact(pair(*op[1:3]))]["values"]
        if op[3] != v["emitted"]:
            raise ValueError("Wrong original amount")
        new.append([*op[:3], v["prior"]])
        count += 1
    if len(pred) != count:
        raise ValueError("Unused prediction")
    return new


def run(val, draw, root, first):
    locked(val / "graded.json", DEVELOPMENT)
    base = root / "number_decode"
    if digest(base / "all/done.json") != PRED or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Drawing or prediction changed")
    meta, idx = inputs(base, "all", "reachable_amount_decoder")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    cases, texts, _ = answers(val.parent / "paired", val, False)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "pred": PRED,
        "draw": DRAW,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "reachable_amount_decoder",
                    "paired_program_peers",
                    "solve_local_seam_graph",
                    "grade_reachable_amounts",
                )
            ),
        },
    }

    def evaluate(i, name):
        d = checked(draw, df, i)
        v = checked(base, idx, i)
        if d["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Changed rank")
        item = d["drawings"]["program"]
        z = {"input": [df[name], idx[name]], "owners": {}, "solutions": {}, "key": None}
        if "invalid" in item:
            if v["pred"]:
                raise ValueError("Prediction on rejection")
            return z
        ops = operations(item, "emitted")
        new = replace_values(ops, v["pred"])
        z["owners"]["prior"] = "emitted" if ops == new else "prior"
        if ops != new or i <= 8:
            p, raw, _ = parse_output(texts["program"][i - 1], "program")
            if raw != ops:
                raise ValueError("Different operations")
            if i <= 8:
                old = item["variants"]["emitted"]
                if "owner" in old:
                    old = item["variants"][old["owner"]]
                if solve(p, raw) != old:
                    raise ValueError("Solver replay failed")
            if ops != new:
                z["solutions"]["prior"] = solve(p, new)
        return z

    archive(root / "prior_exec", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
