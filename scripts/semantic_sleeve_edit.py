"""Write the author's plain/gather declaration into the existing sleeve code and selectively increase ease."""

import argparse
import json
import os
import shutil
from bisect import bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, width
from archived_sleeve_ratio import bounds, decode
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from edit_saved_sleeve_request import repair
from probe_program_cap_ambiguity import canonical
from redistribute_sleeve_cap_segments import redistribute
from sleeve_source_seam_measurements import calibrated_class, features, guarded_class
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def class_from_tape(pattern):
    return sum(s - t for s, t in arcs(pattern)) / 4 > 0.5


def pack_class(source, gather):
    pat = load_garmentcode(read(source))
    edges = arcs(pat)
    bits = width(edges)
    cells = bounds(bits, reserve_plain=True)
    q = ratio(canonical(pat))
    symbol = max(1, min((1 << bits) - 1, bisect_right(cells, q) - 1)) if gather else 0
    if decode(cells, symbol, edges) is not None:
        raise ValueError(
            "Intact source and selected class do not share a feasible cell"
        )
    return format(symbol, f"0{bits}b")


def emphasize(cut, arm, out, gather, *, authored_q=None):
    raw = read(cut)
    measured = ratio(canonical(load_garmentcode(raw)))
    target = min(1.2, (measured if authored_q is None else authored_q) + 0.05)
    with TemporaryDirectory(dir=out.parent) as td:
        result = Path(td) / "result.json"
        if not gather or target == measured:
            shutil.copyfile(cut, result)
        else:
            edit_file(cut, result, arm, target / measured)
            protected, stats = redistribute(
                read(result), "protect_short", piecewise=True, prior=raw
            )
            if any(r["applied"] for r in stats):
                result.write_text(json.dumps(protected, allow_nan=False))
        os.link(result, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("paper", type=Path)
    enc.add_argument(
        "--intent",
        choices=("plain", "gather", "measure", "fine", "coarse", "guarded"),
        required=True,
    )
    enc.add_argument(
        "--if-uncertain",
        choices=("plain", "gather"),
        help="Designer declaration to use if the rounded measurements straddle the threshold",
    )
    for cmd in ("repair", "emphasize"):
        x = sub.add_parser(cmd)
        x.add_argument("paper", type=Path)
        x.add_argument("out", type=Path)
        x.add_argument("--arm-mm", type=float, required=True)
        x.add_argument("--message", required=True)
    a = p.parse_args()
    if a.task == "encode":
        if a.intent == "guarded":
            row = next(
                x
                for x in features(load_garmentcode(read(a.paper)))
                if x["measure"] == "full" and x["round_mm"] == 0.1
            )
            gather = guarded_class(row["mean_excess_mm"], row["segments"])
            if gather is None:
                if a.if_uncertain is None:
                    p.error(
                        "The measured range crosses the 0.05 mm decision threshold; supply the source declaration with --if-uncertain"
                    )
                gather = a.if_uncertain == "gather"
        elif a.intent in ("fine", "coarse"):
            gather = calibrated_class(
                load_garmentcode(read(a.paper)), {"fine": 0.1, "coarse": 1.0}[a.intent]
            )
        elif a.intent == "measure":
            gather = class_from_tape(load_garmentcode(read(a.paper)))
        else:
            gather = a.intent == "gather"
        print(pack_class(a.paper, gather))
    elif a.task == "repair":
        print(json.dumps(repair(a.paper, a.message, a.arm_mm, a.out, consistent=False)))
    else:
        bits = width(arcs(load_garmentcode(read(a.paper))))
        if len(a.message) != bits or set(a.message) - {"0", "1"}:
            p.error("Message must match the saved pattern bit width")
        emphasize(a.paper, a.arm_mm, a.out, bool(int(a.message, 2)))
