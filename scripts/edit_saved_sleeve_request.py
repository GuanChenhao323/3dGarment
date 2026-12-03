"""Repair with a longitudinal floor, then reopen the paper for one of three fullness edits."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import continue_edit, pack, restore
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from probe_program_cap_ambiguity import canonical
from redistribute_sleeve_cap_segments import redistribute
from test_archived_fullness_requests import goal
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def repair(receipt, message, arm, out, *, consistent=True):
    with TemporaryDirectory(dir=out.parent) as td:
        root = Path(td)
        result = root / "restored.json"
        action = restore(receipt, message, arm, result, consistent=consistent)
        floor = False
        if action == 1.0:
            detail = edit_file(
                receipt,
                root / "interval.json",
                arm,
                1.0,
                absolute=True,
                program_bounds=True,
            )
            interval = detail.get("right_sleeve_f", {}).get("interval_mm")
            if interval and interval[1] - interval[0] > 6:
                result = root / "floor.json"
                edit_file(
                    receipt,
                    result,
                    arm,
                    1.0,
                    absolute=True,
                    program_bounds=True,
                    plain_reach_range_mm=(50.0, 50.5),
                    project_evidence=True,
                )
                floor = True
        os.link(result, out)
    return {"action_q": action, "floor": floor}


def apply(cut, request, arm, out):
    if request == "plus10":
        return continue_edit(cut, arm, out)
    raw = read(cut)
    qc = ratio(canonical(load_garmentcode(raw)))
    target = goal(qc, request)
    with TemporaryDirectory(dir=out.parent) as td:
        result = Path(td) / "next.json"
        if request == "half_excess" and target != qc:
            edit_file(
                cut,
                result,
                arm,
                target,
                absolute=True,
                program_bounds=True,
                plain_reach_mm=50,
                project_evidence=True,
            )
        else:
            edit_file(cut, result, arm, target / qc)
        protected, audit = redistribute(
            read(result), "protect_short", piecewise=True, prior=raw
        )
        changed = sum(r["applied"] for r in audit)
        if changed:
            result.write_text(json.dumps(protected, allow_nan=False))
        os.link(result, out)
    return changed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("source", type=Path)
    for task in ("repair", "edit"):
        a = sub.add_parser(task)
        a.add_argument("input", type=Path)
        a.add_argument("out", type=Path)
        a.add_argument("--arm-mm", type=float, required=True)
        if task == "repair":
            a.add_argument("--message", required=True)
        else:
            a.add_argument(
                "--request",
                choices=("plus10", "half_excess", "double_excess"),
                required=True,
            )
    a = p.parse_args()
    if a.task == "encode":
        print(pack(a.source))
    elif a.task == "repair":
        print(json.dumps(repair(a.input, a.message, a.arm_mm, a.out)))
    else:
        print(
            json.dumps(
                {"changed_short_segments": apply(a.input, a.request, a.arm_mm, a.out)}
            )
        )
