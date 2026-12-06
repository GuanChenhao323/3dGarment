"""Write a sleeve record before damage or apply it to a received editable garment."""

import argparse
import json
from copy import deepcopy
from functools import cache
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from estimate_cap_fullness_from_surface import draft_design
from register_paired_sleeve_bodies import load_yaml
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.sleeve_record import (
    pack_length_update,
    pack_sleeves,
    unpack_length_update,
    unpack_sleeves,
    update_origins,
)


def leaves(design):
    if not design["left"]["enable_asym"]["v"]:
        raise ValueError(
            "This record requires independent left and right sleeve settings"
        )
    return [section["sleeve"]["connect_ruffle"] for section in (design["left"], design)]


def encode(spec, design, flags=None, *, source_program=False, bilateral_bits=6):
    settings = leaves(design)
    bounds = [v["range"] for v in settings]
    if source_program:
        if flags is not None:
            raise ValueError(
                "Choose either the source program or explicit source flags"
            )
        ratios = tuple(leaf["v"] for leaf in settings)
        if not all(1 <= q <= hi for q, (_, hi) in zip(ratios, bounds, strict=True)):
            raise ValueError("Invalid declared fullness")
        flags = "".join(str(int(q > 1)) for q in ratios)
    else:
        ratios, measured = observed(spec, fine=True)
        if flags is None:
            flags = "".join(str(int(v)) for v in measured)
    return pack_sleeves(flags, ratios, bounds, bilateral_bits=bilateral_bits)


def infer_current(pattern, template):
    ratios, active = observed(pattern, fine=True)
    design = deepcopy(template)
    values = []
    for leaf, r, flag in zip(leaves(design), ratios, active, strict=True):
        if "v" in leaf:
            raise ValueError("The estimation input must omit both current settings")
        lo, hi = leaf["range"]
        if not lo <= 1 < hi:
            raise ValueError("Unsupported current range")
        q = max(1.0, min(hi, r)) if flag else 1.0
        leaf["v"] = q
        values.append(q)
    return design, tuple(values)


def native_move(design, body, garment_id, *, update_panel_origins=False):
    @cache
    def draft(values):
        d = deepcopy(design)
        for v, q in zip(leaves(d), values, strict=True):
            v["v"] = q
        return draft_design(garment_id, body.parent, d, body_file=body)

    def move(doc, before, after):
        if before == after:
            return doc
        result = relative(doc, draft(before), draft(after))
        if result is None:
            raise ValueError("Native sleeve edit changed incompatible topology")
        if update_panel_origins:
            result = update_origins(result, draft(before), draft(after))
        return result

    return move


def apply(
    spec,
    design,
    body,
    garment_id,
    packet,
    increment,
    *,
    update_panel_origins=False,
    remove_gathers=False,
):
    settings = leaves(design)
    received = tuple(v["v"] for v in settings)
    bounds = [v["range"] for v in settings]
    planned = unpack_sleeves(packet, bounds)
    if not isfinite(increment) or increment <= 0:
        raise ValueError("Invalid positive edit increment")
    edited = (
        (1.0, 1.0)
        if remove_gathers
        else tuple(
            min(hi, q + increment) if q > 1 else 1.0
            for q, (_, hi) in zip(planned, bounds, strict=True)
        )
    )

    move = native_move(
        design, body, garment_id, update_panel_origins=update_panel_origins
    )
    repaired = move(spec, received, planned)
    return repaired, move(repaired, planned, edited)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    sender = commands.add_parser("encode")
    receiver = commands.add_parser("apply")
    for cmd in (sender, receiver):
        cmd.add_argument("pattern", type=Path)
        cmd.add_argument("design", type=Path)
        cmd.add_argument("record", type=Path)
    sender.add_argument("--bilateral-bits", type=int, choices=(6, 7), default=6)
    source = sender.add_mutually_exclusive_group()
    source.add_argument(
        "--source-program",
        action="store_true",
        help="Read the two original fullness settings from the intact design program.",
    )
    source.add_argument(
        "--flags",
        choices=("00", "01", "10", "11"),
        help="Original flags from a separate source. Defaults to the fine geometric ruler.",
    )
    receiver.add_argument("body", type=Path)
    receiver.add_argument(
        "garment_id", help="Identifier used by the native draft seed."
    )
    receiver.add_argument("out", type=Path)
    receiver.add_argument("--increment", type=float, default=0.05)
    receiver.add_argument(
        "--measure-current",
        action="store_true",
        help="Read current fullness from the received paper when both current values are omitted from the template.",
    )
    receiver.add_argument(
        "--update-panel-origins",
        action="store_true",
        help="Apply the native change in initial panel origins alongside each flat edit.",
    )
    length_input = receiver.add_mutually_exclusive_group()
    length_input.add_argument(
        "--measure-left-length",
        action="store_true",
        help="Recover an omitted left length from sleeve reach, cuff depth and arm length.",
    )
    length_input.add_argument(
        "--left-length-update",
        type=Path,
        help="Read the length saved at an authorized later edit.",
    )
    receiver.add_argument(
        "--remove-gathers",
        action="store_true",
        help="After repair, remove fullness from both sleeve caps.",
    )
    update = commands.add_parser("encode-left-length")
    update.add_argument("design", type=Path)
    update.add_argument("record", type=Path)
    a = p.parse_args()
    design = load_yaml(a.design)["design"]
    if a.command == "encode-left-length":
        leaf = design["left"]["sleeve"]["length"]
        data = pack_length_update(leaf["v"], leaf["range"])
        with a.record.open("xb") as f:
            f.write(data)
        return
    spec = json.loads(a.pattern.read_text())
    if a.command == "encode":
        data = encode(
            spec,
            design,
            a.flags,
            source_program=a.source_program,
            bilateral_bits=a.bilateral_bits,
        )
        with a.record.open("xb") as f:
            f.write(data)
        return
    if a.measure_current:
        design, _ = infer_current(spec, design)
    if a.left_length_update:
        leaf = design["left"]["sleeve"]["length"]
        leaf["v"] = unpack_length_update(
            a.left_length_update.read_bytes(), leaf["range"]
        )
    if a.measure_left_length:
        from infer_received_sleeve_length import ruler_length

        value = ruler_length(spec, design, a.body)
        if value is None:
            raise ValueError("Cannot measure left sleeve length on this template")
        design["left"]["sleeve"]["length"]["v"] = value
    repaired, edited = apply(
        spec,
        design,
        a.body,
        a.garment_id,
        a.record.read_bytes(),
        a.increment,
        update_panel_origins=a.update_panel_origins,
        remove_gathers=a.remove_gathers,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    with TemporaryDirectory(dir=a.out.parent) as tmp:
        stage = Path(tmp) / "outputs"
        stage.mkdir()
        for name, doc in (("repaired", repaired), ("edited", edited)):
            (stage / (name + ".json")).write_text(json.dumps(doc, allow_nan=False))
        stage.rename(a.out)


if __name__ == "__main__":
    main()
