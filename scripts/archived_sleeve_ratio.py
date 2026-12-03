"""Store a symmetric sleeve's original fullness and repair future copies with the stored cell."""

import argparse
import json
import math
import os
import shutil
from bisect import bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from infer_shared_construction_factors import oriented_lengths
from probe_program_cap_ambiguity import canonical
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode


def bounds(bits, *, reserve_plain=False):
    if type(bits) is not int or not int(reserve_plain) <= bits <= 8:
        raise ValueError(
            "Use at most eight bits; a reserved plain symbol needs at least one"
        )
    cells = (1 << bits) - int(reserve_plain)
    edges = [1 + i / (5 * cells) for i in range(cells + 1)]
    # A repeated first edge makes symbol zero an exact equality constraint.
    return [1.0, *edges] if reserve_plain else edges


def joins(pattern):
    geometry = canonical(pattern)
    edges = cap_edges(geometry)
    if len(edges) != 4:
        raise ValueError(
            "Expected one sleeve cap on each front/back torso half, on both sides"
        )
    return geometry, edges


def measured_code(edges, ratio, lengths):
    if edges[:2] == [1, 1] and decode(edges, 0, lengths) is None:
        return 0
    return min(len(edges) - 2, bisect_right(edges, ratio) - 1)


def encode(source, bits=3, *, reserve_plain=False):
    edges = bounds(bits, reserve_plain=reserve_plain)
    pattern = load_garmentcode(read(source))
    geometry, roles = joins(pattern)
    stored = oriented_lengths(geometry)
    pairs = [stored[roles["right", half]] for half in ("f", "b")]
    if any(min(s, t) <= 0 for s, t in pairs):
        raise ValueError("Nonpositive archived seam")
    ratio = sum(s for s, t in pairs) / sum(t for s, t in pairs)
    # The protocol clips the measured ratio at the two supported fullness limits.
    ratio = min(edges[-1], max(edges[0], ratio))
    lengths = [
        (pattern.edge(s).length(), pattern.edge(t).length()) for s, t in roles.values()
    ]
    code = measured_code(edges, ratio, lengths)
    if decode(edges, code, lengths) is not None:
        raise ValueError(
            "This intact source cannot be represented by one common fullness cell at the 3 mm tolerance"
        )
    return code


def decode(intervals, code, lengths):
    if type(code) is not int or not 0 <= code < len(intervals) - 1:
        raise ValueError("Stored code outside its bit budget")
    if len(lengths) != 4 or any(
        min(s, t) <= 0 or not all(map(math.isfinite, (s, t))) for s, t in lengths
    ):
        raise ValueError("Expected four finite positive sewing lengths")
    lo, hi = intervals[code : code + 2]
    lower = max(lo, max((s - 3) / t for s, t in lengths))
    upper = min(hi, min((s + 3) / t for s, t in lengths))
    return None if lower <= upper else (lo + hi) / 2


def repair(receipt, code, arm_mm, output, bits=3, *, reserve_plain=False):
    if not math.isfinite(arm_mm) or arm_mm <= 0:
        raise ValueError("Supply a positive avatar arm length in millimetres")
    intervals = bounds(bits, reserve_plain=reserve_plain)
    pattern = load_garmentcode(read(receipt))
    _, roles = joins(pattern)
    lengths = [
        (pattern.edge(s).length(), pattern.edge(t).length()) for s, t in roles.values()
    ]
    target = decode(intervals, code, lengths)
    with TemporaryDirectory(dir=output.parent) as tmp:
        cut = Path(tmp) / "repair.json"
        if target is None:
            shutil.copyfile(receipt, cut)
        else:
            edit_file(receipt, cut, arm_mm, target, absolute=True, program_bounds=True)
        # Publish a finished cut exclusively, including the unchanged original bytes on a keep.
        os.link(cut, output)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    enc = sub.add_parser(
        "encode", help="Read an intact archival cut and print its cell number"
    )
    enc.add_argument("source", type=Path)
    dec = sub.add_parser("repair", help="Apply a stored cell to a later receipt")
    dec.add_argument("receipt", type=Path)
    dec.add_argument("output", type=Path)
    dec.add_argument("--code", type=int, required=True)
    dec.add_argument("--arm-mm", type=float, required=True)
    for cmd in (enc, dec):
        cmd.add_argument("--bits", type=int, default=3, choices=range(9))
        cmd.add_argument(
            "--reserve-plain",
            action="store_true",
            help="Reserve symbol zero for exact equality; both endpoints must use the same codebook",
        )
    args = parser.parse_args()
    if args.command == "encode":
        print(encode(args.source, args.bits, reserve_plain=args.reserve_plain))
    else:
        q = repair(
            args.receipt,
            args.code,
            args.arm_mm,
            args.output,
            args.bits,
            reserve_plain=args.reserve_plain,
        )
        print(json.dumps({"action": "keep" if q is None else "repair", "fullness": q}))
