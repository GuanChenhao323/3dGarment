"""Apply the identical direct length formula to independently supplied rule sources."""

import argparse
import json
from pathlib import Path

from audit_amount_prior import EXEC
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_edge_balance import role, scale
from grade_edge_balance import PRED
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations
from predict_edge_balance import reconstruct
from predict_stitch_program import digest
from seam_fragments import signature

from sewable.gen.stitch_program import compact

PLAN = Path("docs/direct-balance-controls.md")
METHODS = ("equal", "procedure", "emitted", "shift", "prior", "hybrid", "ease_floor")


def assign(key, v, emitted, procedure, prior, other):
    a, b = json.loads(key)
    if any(compact(pair(*x[1:3])) != key for x in (emitted, procedure, prior, other)):
        raise ValueError("Changed addresses")
    if role(emitted) != v["emitted"] or prior[:3] != emitted[:3]:
        raise ValueError("Different prediction")
    compatible = emitted[0] != "seam_equal" and emitted[:3] == procedure[:3]
    hybrid = procedure if compatible else emitted
    m = scale(*v["lengths"]["raw"])
    result = {}
    for name, op in zip(
        METHODS,
        (["seam_equal", a, b], procedure, emitted, other, prior, hybrid, emitted),
        strict=True,
    ):
        z = role(op)
        factor = 0 if name == "ease_floor" and op[0] == "ease" else (z[1] + z[3]) / 10
        result[name] = {"op": op, "lengths": reconstruct(m, factor)}
    if result["emitted"]["lengths"] != v["lengths"]["direct"]:
        raise ValueError("Failed direct replay")
    return {
        "variants": result,
        "compatible": int(compatible),
        "changed": int(hybrid != emitted),
        "rotated": int(other != emitted),
        "other": v["other"],
    }


def index(ops):
    result = {compact(pair(*x[1:3])): x for x in ops}
    if len(result) != len(ops):
        raise ValueError("Repeated address")
    return result


def run(val, draw, root, first):
    locked(val / "graded.json", DEVELOPMENT)
    src = root / "edge_balance/predict"
    prior = root / "prior_exec"
    if (
        digest(src / "all/done.json") != PRED
        or digest(draw / "all/done.json") != DRAW
        or digest(prior / "all/done.json") != EXEC
    ):
        raise ValueError("Wrong study")
    meta, ff = inputs(src, "all", "predict_edge_balance")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    _, ef = inputs(prior, "all", "execute_amount_prior")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "prior": EXEC,
        "pred": PRED,
        "draw": DRAW,
        "plan": digest(PLAN),
        "helpers": {
            **meta["helpers"],
            **signature(
                ("predict_edge_balance", "execute_amount_prior", "grade_edge_balance")
            ),
        },
    }
    pool = {}

    def policy(i):
        if i not in pool:
            x = checked(draw, df, i)["drawings"]["program"]
            pool[i] = (
                None
                if "invalid" in x
                else [index(operations(x, m)) for m in ("emitted", "procedure")]
            )
        return pool[i]

    def evaluate(i, name):
        p = checked(src, ff, i)
        u = checked(prior, ef, i)
        if u["input"][0] != df[name] or p["input"] != df[name]:
            raise ValueError("Different inputs")
        pairwise = policy(i)
        items = {}
        if pairwise is not None:
            ops, proc = pairwise
            pri = (
                index(u["solutions"]["prior"]["operations"])
                if "prior" in u["solutions"]
                else ops
            )
            if ops.keys() != p["predictions"].keys():
                raise ValueError("Missing pair")
            for k, v in p["predictions"].items():
                items[k] = assign(
                    k, v, ops[k], proc[k], pri[k], policy(v["other"])[0][k]
                )
        return {"input": [df[name], ff[name], ef[name]], "items": items}

    archive(root / "edge_balance/direct", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
