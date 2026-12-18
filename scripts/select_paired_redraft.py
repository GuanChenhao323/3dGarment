"""Select an archived 8B proposal without access to correspondence or reference grades."""

import argparse
import hashlib
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_external_8b import drawings
from paired_endpoint import DEVELOPMENT, PLAN, cohort, locked
from paired_program_peers import DRAW, archive
from predict_stitch_program import collect, digest
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.check.runner import check_pattern
from sewable.gen.stitch_program import compact

PROTOCOL = Path("docs/paired-redraft.md")
CANDIDATES = {
    "G": ("geometry", "procedure"),
    "P": ("program", "procedure"),
    "E": ("program", "emitted"),
}


def candidate(state, item, method):
    status, q, motion = state
    if status != "scored":
        return {"status": status, "accepted": False, "usable": False}
    v = item["variants"][method]
    if "owner" in v:
        v = item["variants"][v["owner"]]
    ops = v["operations"]
    summary = check_pattern(q).summary()
    cut = summary["T1"]["status"]
    structural = summary["T0"]["status"]
    bad = sum(residual(q, x) > 3 for x in ops)
    own = bool(ops) and not bad
    passed = ("pass", "warn")
    return {
        "status": status,
        "usable": True,
        "accepted": own and structural in passed and cut in passed,
        "bad": bad,
        "own": own,
        "t0": structural,
        "t1": cut,
        "motion": motion,
    }


def prefer(states, a, b, checks=True):
    x, y = states[a], states[b]
    if y["usable"] and (
        not x["usable"] or (checks and y["accepted"] and not x["accepted"])
    ):
        return b
    return a


def choose(states):
    lookup = prefer(states, "G", "P")
    native = prefer(states, "G", "E")
    return {
        **{k: k for k in CANDIDATES},
        "fallback": prefer(states, "G", "P", False),
        "lookup": lookup,
        "native": native,
        "frozen": "G" if lookup == "G" else "E",
        "reverse": "G" if native == "G" else "P",
        "lookup_alt": prefer(states, "P", "G"),
        "native_alt": prefer(states, "E", "G"),
    }


def run(val, draw, out, first):
    seal = locked(val / "graded.json", DEVELOPMENT)
    plan = locked(val / "plan.json", PLAN)
    data = locked(val / "inputs.json", plan["inputs"])
    cohort(data, "val", 500)
    proof = locked(val / "grade/protocol.json", seal["protocol"])
    if digest(draw / "all/done.json") != DRAW:
        raise ValueError("Changed development projections")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    texts = {}
    for j, arm in enumerate(("geometry", "program")):
        spec, t = collect(val, arm, data)
        if (
            spec != proof[arm]
            or hashlib.sha256(compact(t).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Generation drift")
        texts[arm] = t
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PROTOCOL),
        "validation": DEVELOPMENT,
        "draw": DRAW,
        "helpers": signature(
            (
                "paired_program_peers",
                "paired_endpoint",
                "grade_external_8b",
                "solve_local_seam_graph",
                "predict_stitch_program",
                "score_stitch_program",
                "compare_vertex_transfer",
                "draw_port_stream",
                "score_coupled_images",
            )
        ),
        "checks": {
            k: digest(Path("sewable/check") / k)
            for k in ("runner.py", "t0_structure.py", "t1_cut.py", "config.py")
        },
    }

    def evaluate(i, name):
        d = checked(draw, df, i)
        if d["design"] != data["cases"][i - 1]["design_id"]:
            raise ValueError("Design order")
        items = d["drawings"]
        restored = {k: drawings(t[i - 1], k, items[k]) for k, t in texts.items()}
        states = {
            k: candidate(restored[arm][m], items[arm], m)
            for k, (arm, m) in CANDIDATES.items()
        }
        return {"input": df[name], "states": states, "choices": choose(states)}

    archive(out, stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
