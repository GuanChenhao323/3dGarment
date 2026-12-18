"""Apply the same two-proposal rule to fixed alternative instruction sources."""

import argparse
import hashlib
from pathlib import Path

from break_redraft_ties import PICKS, decide
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_external_8b import drawings
from paired_endpoint import DEVELOPMENT, PLAN, cohort, locked
from paired_program_peers import DRAW, archive
from predict_stitch_program import collect, digest
from seam_fragments import signature
from select_paired_redraft import candidate, prefer

from sewable.gen.stitch_program import compact

PROTOCOL = Path("docs/redraft-supervision.md")
RULES = {
    "equal": ("equal", "equal"),
    "measured": ("length", "length"),
    "procedure": ("procedure", "procedure"),
    "native": ("procedure", "emitted"),
}
ARMS = ("geometry", "program")


def select(x, y):
    if x["accepted"] and y["accepted"]:
        return int(y["motion"] < x["motion"])
    return prefer([x, y], 0, 1)


def run(val, draw, root, first):
    pick = root / "redraft_select"
    seal = locked(val / "graded.json", DEVELOPMENT)
    data = locked(val / "inputs.json", locked(val / "plan.json", PLAN)["inputs"])
    cohort(data, "val", 500)
    proof = locked(val / "grade/protocol.json", seal["protocol"])
    if (
        digest(draw / "all/done.json") != DRAW
        or digest(pick / "all/done.json") != PICKS
    ):
        raise ValueError("Development only")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    meta, pf = inputs(pick, "all", "select_paired_redraft")
    texts = {}
    for j, arm in enumerate(ARMS):
        spec, t = collect(val, arm, data)
        if (
            spec != proof[arm]
            or hashlib.sha256(compact(t).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Changed generations")
        texts[arm] = t
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PROTOCOL),
        "draw": DRAW,
        "previous": PICKS,
        "helpers": {
            **meta["helpers"],
            **signature(("select_paired_redraft", "break_redraft_ties")),
        },
    }

    def evaluate(i, name):
        d = checked(draw, df, i)
        old = checked(pick, pf, i)
        if d["design"] != data["cases"][i - 1]["design_id"] or old["input"] != df[name]:
            raise ValueError("Changed generation")
        states = {}
        for j, a in enumerate(ARMS):
            item = d["drawings"][a]
            restored = drawings(texts[a][i - 1], a, item)
            for m in sorted({v[j] for v in RULES.values()}):
                states[a + "_" + m] = candidate(restored[m], item, m)
        for k, key in zip(
            ("G", "P", "E"),
            ("geometry_procedure", "program_procedure", "program_emitted"),
            strict=True,
        ):
            if old["states"][k] != states[key]:
                raise ValueError("Changed eligibility")
        choices = {
            k: select(*(states[a + "_" + m] for a, m in zip(ARMS, v, strict=True)))
            for k, v in RULES.items()
        }
        prior = decide(old["states"])["choices"]
        if choices["native"] != (prior["native_min"] != "G") or choices[
            "procedure"
        ] != (prior["lookup_min"] != "G"):
            raise ValueError("Changed choices")
        return {"input": [df[name], pf[name]], "states": states, "choices": choices}

    archive(root / "redraft_rules", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
