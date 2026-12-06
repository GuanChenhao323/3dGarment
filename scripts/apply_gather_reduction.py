"""Store a unilateral gather byte, repair a received pattern, and handle a later reduction."""

import argparse
import json
import os
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from apply_sleeve_record import infer_current, leaves, native_move
from register_paired_sleeve_bodies import load_yaml

from sewable.core.sleeve_menu import pack_menu_unilateral, unpack_menu_unilateral
from sewable.core.sleeve_prefix import (
    pack_center_unilateral,
    unpack_center_unilateral,
    reduce_center_unilateral,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    encode = subs.add_parser(
        "encode", help="Record the author's original independent sleeve settings."
    )
    repair = subs.add_parser(
        "repair", help="Write the repaired paper before any later reduction is chosen."
    )
    edit = subs.add_parser(
        "edit",
        help="Reduce a repaired gather, then increase each surviving gather by 0.05.",
    )
    for cmd in (encode, repair, edit):
        cmd.add_argument("design", type=Path)
        cmd.add_argument("record", type=Path)
        cmd.add_argument(
            "--menu",
            nargs="+",
            type=float,
            metavar="D",
            help="Use the listed shared reductions when encoding and decoding. Omit for the queryable center code.",
        )
    for cmd in (repair, edit):
        cmd.add_argument(
            "pattern",
            type=Path,
            help="Received paper for repair, repaired paper for edit.",
        )
        cmd.add_argument("body", type=Path)
        cmd.add_argument("garment_id")
        cmd.add_argument("out", type=Path)
    repair.add_argument(
        "--measure-current",
        action="store_true",
        help="Infer missing current fullness from the received paper.",
    )
    edit.add_argument("--decrement", type=float, required=True)
    edit.add_argument(
        "--survives",
        choices=("yes", "no"),
        help="Answer the one-bit question from an ambiguous center byte.",
    )
    a = p.parse_args()
    design = load_yaml(a.design)["design"]
    settings = leaves(design)
    bounds = tuple(s["range"] for s in settings)
    if a.command == "encode":
        qs = tuple(s["v"] for s in settings)
        mask = "".join(str(int(q > 1)) for q in qs)
        data = (
            pack_menu_unilateral(mask, qs, bounds, a.menu)
            if a.menu is not None
            else pack_center_unilateral(mask, qs, bounds)
        )
        a.record.parent.mkdir(parents=True, exist_ok=True)
        with a.record.open("xb") as stream:
            stream.write(data)
        return 0

    packet = a.record.read_bytes()
    planned = (
        unpack_menu_unilateral(packet, bounds, a.menu)
        if a.menu is not None
        else unpack_center_unilateral(packet, bounds)
    )
    if a.command == "edit":
        if not isfinite(a.decrement) or a.decrement < 0:
            p.error("The decrement must be finite and nonnegative.")
        if a.menu is not None:
            if a.survives is not None:
                p.error("The fixed menu decoder takes no reply.")
            cutoff = 1.0 + a.decrement
            reduced = tuple(1.0 + max(0.0, q - cutoff) for q in planned)
        else:
            reduced = reduce_center_unilateral(packet, bounds, a.decrement)
            if reduced is None:
                if a.survives is None:
                    print(
                        json.dumps(
                            {
                                "status": "reply_required",
                                "cutoff": 1.0 + a.decrement,
                                "question": "Was original fullness strictly above the cutoff?",
                                "answers": ["yes", "no"],
                            }
                        )
                    )
                    return 3
                reduced = reduce_center_unilateral(
                    packet, bounds, a.decrement, survives=a.survives == "yes"
                )
            elif a.survives is not None:
                p.error("This reduction is already determined by the record.")
    if a.out.exists():
        raise FileExistsError(a.out)
    spec = json.loads(a.pattern.read_text(encoding="utf8"))
    if a.command == "repair" and a.measure_current:
        design, received = infer_current(spec, design)
    elif a.command == "repair":
        received = tuple(s["v"] for s in settings)
    move = native_move(design, a.body, a.garment_id)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.out.parent) as tmp:
        if a.command == "repair":
            result = move(spec, received, planned)
            f = Path(tmp) / "repaired.json"
            f.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
            os.link(f, a.out)
        else:
            raised = tuple(
                min(hi, q + 0.05) if q > 1 else 1.0
                for q, (_, hi) in zip(reduced, bounds, strict=True)
            )
            cut = move(spec, planned, reduced)
            final = move(cut, reduced, raised)
            dest = Path(tmp) / "edits"
            dest.mkdir()
            for name, doc in (("reduced", cut), ("increased", final)):
                (dest / (name + ".json")).write_text(
                    json.dumps(doc, allow_nan=False), encoding="utf8"
                )
            dest.rename(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
