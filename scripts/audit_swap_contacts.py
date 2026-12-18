"""Locate violated and provably unreachable predicted requests at the edited boundary."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_contact_swap import PRED
from grade_contact_swap import EXEC
from grade_external_8b import drawings
from paired_program_peers import archive
from predict_stitch_program import digest
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import impossible
from select_contact_swap import EDITS, PLAN
from select_paired_redraft import residual

SEL = "4c77551f5cc8b94d4a344c575b37c0138971570ddb82a7e9dacbb521cad6dceb"
ORIGINS = ("retained", "crossing", "inside")
METRICS = ("total", "before", "excluded", "after", "repaired", "harmed")


def origin(op, names):
    return ORIGINS[int(op[1][0] in names) + int(op[2][0] in names)]


def audit(entry, item, old):
    new = set(entry["new"])
    text = entry["text"]
    p, ops, _ = parse_output(text, "program")
    result = drawings(text, "program", item)
    status, q, motion = result["emitted"]
    if status != "scored" or old["motion"] != motion:
        raise ValueError("Invalid selected drawing")
    blocked = impossible(p, ops)
    bad = {i for i, op in enumerate(ops) if residual(q, op) > 3}
    if not blocked <= bad or old["own"] != bool(ops and not bad):
        raise ValueError("Contradicted length bound")
    totals = {k: Counter() for k in ORIGINS}
    failed = []
    for i, op in enumerate(ops):
        k = origin(op, new)
        before = residual(p, op) > 3
        after = i in bad
        totals[k].update(
            total=1,
            before=int(before),
            excluded=int(i in blocked),
            after=int(after),
            repaired=int(before and not after),
            harmed=int(after and not before),
        )
        if before or after:
            failed.append([i, k, int(i in blocked), residual(p, op), residual(q, op)])
    if totals["retained"]["total"] != len(entry["kept"]):
        raise ValueError("Retained count")
    return {"counts": totals, "failed": failed}


def run(root, first):
    paths = [
        (root / "contact_swap", "plan_contact_swap", PRED),
        (root / "contact_execute", "execute_contact_swap", EXEC),
        (root / "contact_select", "select_contact_swap", SEL),
    ]
    files = []
    for path, code, h in paths:
        if digest(path / "all/done.json") != h:
            raise ValueError("Stale inputs")
        meta, f = inputs(path, "all", code)
        files.append(f)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": [h for _, _, h in paths],
        "helpers": {
            **meta["helpers"],
            **signature(
                ("select_contact_swap", "seam_reach", "repair_rectangular_panels")
            ),
        },
    }

    def evaluate(i, name):
        sig = [f[name] for f in files]
        p, e, s = [
            checked(path, f, i) for (path, _, _), f in zip(paths, files, strict=True)
        ]
        if s["input"][:2] != sig[:2] or p["input"][2] != s["input"][2]:
            raise ValueError("Different selections")
        arms = p["hosts"]["program"]
        decisions = {}
        for m in EDITS:
            owner = e["owners"][m]
            if owner != "host" and owner not in decisions:
                decisions[owner] = audit(
                    arms["edits"][arms["choices"][m]],
                    e["draws"][owner],
                    s["states"][owner]["emitted"],
                )
        return {"input": sig, "edits": decisions, "owners": e["owners"]}

    rows = archive(root / "contact_limits", stamp, first, evaluate)
    print("Audited", len(rows), "images")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
