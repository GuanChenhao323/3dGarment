"""Read archived suffixes and apply the frozen numerical method on Geometry drawings."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from continue_generated_geometry import check, prefix
from draw_port_stream import checked
from fit_contour_amounts import load_fit
from grade_symmetric_execution import PRED
from paired_endpoint import locked
from paired_program_peers import archive, solve
from predict_stitch_program import digest
from project_contour_amounts import choose
from project_geometry_amounts import original, source, tighten
from score_stitch_program import parse_output
from seam_fragments import signature

ANSWERS = "b00fa210f0cbedfff92e0ed416e0f36a2898675cdc8a0047639244f9cf4e7900"
SPEC = Path("docs/continued-roles.md")


def candidate(item, projection):
    key = projection["owners"]["contour_tight"]
    return original(item) if key == "direct" else projection["solutions"][key]


def propose(text, item, projection, response, bank):
    check(text, response)
    if "invalid" in item:
        if response["status"] != "generation_rejected" or not projection["rejected"]:
            raise ValueError("Changed rejection")
        return {"status": "rejected"}
    if response["status"] != "complete" or projection["rejected"]:
        raise ValueError("Invalid suffix")
    p, ops, reason = parse_output(prefix(text) + response["suffix"], "program")
    if reason or ops is None:
        raise ValueError("Malformed continuation")
    choices, backoff = choose(p, json.loads(text), ops, bank)
    new = choices["contour"]
    if [v[:3] for v in new] != [v[:3] for v in ops]:
        raise ValueError("Changed addresses or donor")
    other = candidate(item, projection)
    if new == other["operations"]:
        return {"status": "same", "backoff": backoff}
    s = solve(p, new)
    t, note = tighten(p, s)
    return {
        "status": "different",
        "backoff": backoff,
        "before": s,
        "note": note,
        "update": t,
    }


def run(val, draw, bridge, root, first):
    cases, texts, idx = source(val, draw, root)
    bank = load_fit(root)
    pred = root / "geometry_control"
    plan, pf = inputs(pred, "all", "project_geometry_amounts")
    answers = locked(bridge / "all.json", ANSWERS)
    if (
        digest(pred / "all/done.json") != PRED
        or answers["protocol"] != digest(bridge / "protocol.json")
        or len(answers["files"]) != 500
    ):
        raise ValueError("Changed source")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "sources": [PRED, ANSWERS],
        "helpers": {
            **plan["helpers"],
            **signature(
                (
                    "project_geometry_amounts",
                    "continue_generated_geometry",
                    "grade_symmetric_execution",
                    "paired_endpoint",
                )
            ),
        },
    }

    def evaluate(i, name):
        d = checked(draw, idx, i)
        g = checked(pred, pf, i)
        a = locked(bridge / name, answers["files"][name])
        if not (
            d["design"] == cases[i - 1]["design_id"]
            and g["input"] == idx[name]
            and a["rank"] == i
            and a["protocol"] == answers["protocol"]
        ):
            raise ValueError("Wrong answer")
        return {
            "input": [idx[name], pf[name], answers["files"][name]],
            **propose(texts[i - 1], d["drawings"]["geometry"], g, a["response"], bank),
        }

    out = root / "continued_roles"
    rows = archive(out, stamp, first, evaluate)
    print(
        "rejected same changed",
        *[
            sum(r["status"] == k for r in rows)
            for k in ("rejected", "same", "different")
        ],
    )
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("val", "draw", "bridge", "root"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
