"""Decide whether to take the edited pattern without loading reference geometry."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_contact_swap import PRED
from grade_contact_swap import EXEC, RULES
from grade_external_8b import drawings
from paired_program_peers import DRAW, archive
from predict_stitch_program import digest
from seam_fragments import signature
from select_by_draft import predictions
from select_paired_redraft import candidate
from solve_local_seam_graph import residual

PLAN = Path("docs/contact-selection.md")
EDITS = ("free", "fixed")


def accept(host, edit):
    return edit["accepted"] and (
        not host["accepted"] or edit["motion"] < host["motion"]
    )


def state(text, item):
    restored = drawings(text, "program", item)
    cache = {}
    result = {}
    for k in RULES:
        status, q, motion = restored[k]
        if status != "scored":
            result[k] = {"accepted": False, "status": status}
            continue
        owner = item["variants"][k].get("owner", k)
        if owner not in cache:
            ops = item["variants"][owner]["operations"]
            if ops and all(residual(q, op) <= 3 for op in ops):
                v = candidate(restored[k], item, k)
            else:
                v = {
                    "accepted": False,
                    "own": False,
                    "status": status,
                    "motion": motion,
                }
            cache[owner] = {**v, "n": len(ops)}
        result[k] = cache[owner]
    return result


def run(val, draw, root, first):
    data, texts = predictions(val)
    sources = [
        (root / "contact_swap", "plan_contact_swap", PRED),
        (root / "contact_execute", "execute_contact_swap", EXEC),
        (draw, "project_stitch_addresses", DRAW),
    ]
    files = []
    for path, code, h in sources:
        if digest(path / "all/done.json") != h:
            raise ValueError("Changed proposal")
        meta, f = inputs(path, "all", code)
        files.append(f)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": [h for _, _, h in sources],
        "checks": {
            p.name: digest(p) for p in sorted(Path("sewable/check").glob("*.py"))
        },
        "helpers": {
            **meta["helpers"],
            **signature(
                tuple(k for _, k, _ in sources)
                + (
                    "compare_vertex_transfer",
                    "paired_program_peers",
                    "select_by_draft",
                    "grade_external_8b",
                    "grade_contact_swap",
                    "select_paired_redraft",
                )
            ),
        },
    }

    def evaluate(i, name):
        p, e, host = [
            checked(path, f, i) for (path, _, _), f in zip(sources, files, strict=True)
        ]
        if (
            p["input"][2] != files[2][name]
            or e["input"] != files[0][name]
            or host["design"] != data["cases"][i - 1]["design_id"]
        ):
            raise ValueError("Rank drift")
        states = {}
        choices = {}
        plan = p["hosts"]["program"]
        for mode in EDITS:
            owner = e["owners"][mode]
            if owner != "host":
                if "host" not in states:
                    states["host"] = state(
                        texts["program"][i - 1], host["drawings"]["program"]
                    )
                if owner not in states:
                    t = plan["edits"][plan["choices"][mode]]["text"]
                    states[owner] = state(t, e["draws"][owner])
            choices[mode] = {
                k: mode
                if owner != "host" and accept(states["host"][k], states[owner][k])
                else "host"
                for k in RULES
            }
        return {"input": [f[name] for f in files], "states": states, "choices": choices}

    rows = archive(root / "contact_select", stamp, first, evaluate)
    for m in EDITS:
        print(m, {k: sum(r["choices"][m][k] == m for r in rows) for k in RULES})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
