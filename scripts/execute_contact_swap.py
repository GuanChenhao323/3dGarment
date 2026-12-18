"""Run the four instruction policies on selected Program replacements, without grading."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import load
from paired_program_peers import archive
from plan_contact_swap import PLAN
from predict_stitch_program import digest
from project_stitch_addresses import draw
from seam_fragments import signature

PRED = "ab77b04b6e4055b4873a2184a1a4a8b1b80e93ab85b13e7c11a0676ce67732b9"


def run(data, fit, root, first):
    src = root / "contact_swap"
    meta, ff = inputs(src, "all", "plan_contact_swap")
    if (
        digest(src / "all/done.json") != PRED
        or meta["lookup"] != digest(fit / "all/done.json")
        or meta["plan"] != digest(PLAN)
    ):
        raise ValueError("Changed generation")
    table = load(data, fit, "all")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "input": PRED,
        "plan": meta["plan"],
        "helpers": {**meta["helpers"], **signature(("plan_contact_swap",))},
    }

    def evaluate(i, name):
        p = checked(src, ff, i)["hosts"]["program"]
        cache = {}
        own = {}
        draws = {}
        for m, k in p["choices"].items():
            if k == "host":
                own[m] = k
                continue
            entry = p["edits"][k]
            text = entry["text"]
            owner = cache.setdefault(text, m)
            own[m] = owner
            if owner == m:
                g = draw(text, "program", table)
                if bool(entry["invalid"]) != ("invalid" in g):
                    raise ValueError("Rejection changed")
                draws[m] = g
        return {"input": ff[name], "owners": own, "draws": draws}

    rows = archive(root / "contact_execute", stamp, first, evaluate)
    print("Solved", sum(len(r["draws"]) for r in rows), "distinct edited drawings")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "fit", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
