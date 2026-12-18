"""Choose between sealed projections using the generated program and the training lookup."""

import argparse
import math
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from exempt_seams import DRAW, setup, source
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from score_coupled_images import displacement
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact

PLAN = "14dc59b40daafceb63984a7741674d64d6e87315d1de6495ef3477869c25848c"
SPEC = Path("docs/selective-gathers.md")
GATES = ("agreement", "feasible", "both")


def decide(ops, table, errors):
    if len(errors) != len(ops) or any(not math.isfinite(x) or x < 0 for x in errors):
        raise ValueError("Invalid residual")
    # setup has already verified the paired addresses and their order.
    agreed = all(
        a[:3] == b[:3] for a, b in zip(ops, table, strict=True) if a[0] == "gather"
    )
    feasible = bool(ops) and max(errors) <= 3
    return {
        "agreement": int(agreed),
        "feasible": int(feasible),
        "both": int(agreed and feasible),
    }


def select(text, item, projected):
    ready = setup(text, item)
    if projected["rejected"] != (ready is None):
        raise ValueError("Different generation failure")
    if ready is None:
        return {"rejected": 1, "different": 0, "gathers": 0, **dict.fromkeys(GATES, 0)}
    p, base, ops, _ = ready
    full = base["emitted"]
    partial = projected["plans"]["add_ease"]
    if partial["status"] != "ok" or compact(ops["add_ease"]) != compact(
        partial["operations"]
    ):
        raise ValueError("Missing partial solution")
    request = full["operations"]
    gathers = sum(v[0] == "gather" for v in request)
    different = int(compact(full["vertices"]) != compact(partial["vertices"]))
    if not gathers and different:
        raise ValueError("Equal objectives changed the drawing")
    q = p.copy()
    for name, panel in q.panels.items():
        panel.vertices[:] = full["vertices"][name]
        panel.sync_edges()
    if not 0 <= displacement(p, q) <= 10.00001:
        raise ValueError("Unexpected movement")
    votes = decide(
        request, base["procedure"]["operations"], [residual(q, x) for x in request]
    )
    return {"rejected": 0, "different": different, "gathers": gathers, **votes}


def run(root, data, validation, draw, first):
    private(root)
    plans = root / "exempt_plans"
    out = root / "selective_gathers"
    meta, idx = inputs(plans, "all", "exempt_seams")
    _, df, cases, texts = source(data, validation, draw)
    if digest(plans / "all/done.json") != PLAN or meta["source_data"] != DRAW:
        raise ValueError("Wrong projections")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "code_name": Path(__file__).name,
            "helpers": {
                **meta["helpers"],
                **signature(("exempt_seams", "solve_local_seam_graph")),
            },
            "plans": PLAN,
            "spec": digest(SPEC),
            "draw": DRAW,
        },
    )
    if not first:
        _, pilot = inputs(out, "first", Path(__file__).stem)
    sig = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        d = checked(draw, df, i)
        projected = checked(plans, idx, i)
        if projected["input"] != df[name] or cases[i - 1]["design_id"] != d["design"]:
            raise ValueError("Wrong input")
        result = select(texts[i - 1], d["drawings"]["program"], projected)
        row = {"rank": i, "input": [idx[name], df[name]], "source": sig, **result}
        if not first and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "validation", "draw"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
