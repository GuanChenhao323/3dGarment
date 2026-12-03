"""Archive an intact sleeve and reopen its repaired pattern for a 10% fullness edit."""

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from archived_sleeve_ratio import bounds, decode, encode, joins
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from redistribute_sleeve_cap_segments import redistribute

from sewable.core.pattern import load_garmentcode


def arcs(pattern):
    _, pairs = joins(pattern)
    return [
        (pattern.edge(s).length(), pattern.edge(t).length()) for s, t in pairs.values()
    ]


def width(edges):
    longest = max(t for _, t in edges)
    return max(3, math.ceil(math.log2(1 + 0.11 * longest / 3)))


def pack(path):
    bits = width(arcs(load_garmentcode(read(path))))
    value = encode(path, bits, reserve_plain=True)
    return format(value, f"0{bits}b")


def restore(receipt, message, arm, out, *, consistent=True):
    observed = arcs(load_garmentcode(read(receipt)))
    bits = width(observed)
    if len(message) != bits or set(message) - {"0", "1"}:
        raise ValueError(
            "Message length or contents do not match the receiver's geometric schedule"
        )
    value = int(message, 2)
    cells = bounds(bits, reserve_plain=True)
    target = decode(cells, value, observed)
    if (
        consistent
        and value > 0
        and target is None
        and decode(cells, 0, observed) is None
    ):
        target = (cells[value] + cells[value + 1]) / 2
    with TemporaryDirectory(dir=out.parent) as td:
        result = Path(td) / "cut.json"
        if target is None:
            shutil.copyfile(receipt, result)
        else:
            edit_file(receipt, result, arm, target, absolute=True, program_bounds=True)
        os.link(result, out)
    return target


def continue_edit(cut, arm, out, *, protect=True):
    with TemporaryDirectory(dir=out.parent) as td:
        edited = Path(td) / "edit.json"
        edit_file(cut, edited, arm, 1.1)
        applied = 0
        if protect:
            result, audit = redistribute(
                read(edited), "protect_short", piecewise=True, prior=read(cut)
            )
            applied = sum(r["applied"] for r in audit)
            if applied:
                edited.write_text(json.dumps(result, allow_nan=False))
        os.link(edited, out)
    return applied


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    enc = commands.add_parser("encode")
    enc.add_argument("source", type=Path)
    for name in ("repair", "edit"):
        sub = commands.add_parser(name)
        sub.add_argument("paper", type=Path)
        sub.add_argument("out", type=Path)
        sub.add_argument("--arm-mm", type=float, required=True)
        if name == "repair":
            sub.add_argument("--message", required=True)
            sub.add_argument("--interval-only", action="store_true")
        else:
            sub.add_argument("--unprotected", action="store_true")
    a = p.parse_args()
    if a.command == "encode":
        print(pack(a.source))
    elif a.command == "repair":
        print(
            json.dumps(
                {
                    "action_q": restore(
                        a.paper,
                        a.message,
                        a.arm_mm,
                        a.out,
                        consistent=not a.interval_only,
                    )
                }
            )
        )
    else:
        print(
            json.dumps(
                {
                    "modified_short_segments": continue_edit(
                        a.paper, a.arm_mm, a.out, protect=not a.unprotected
                    )
                }
            )
        )
