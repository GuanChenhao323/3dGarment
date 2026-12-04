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

from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def leaves(design):
    if not design["left"]["enable_asym"]["v"]:
        raise ValueError(
            "This record requires independent left and right sleeve settings"
        )
    return [section["sleeve"]["connect_ruffle"] for section in (design["left"], design)]


def encode(spec, design, flags=None):
    ratios, fine_flags = observed(spec, fine=True)
    if flags is None:
        flags = "".join(str(int(v)) for v in fine_flags)
    return pack_sleeves(flags, ratios, [v["range"] for v in leaves(design)])


def apply(spec, design, body, garment_id, packet, increment):
    settings = leaves(design)
    received = tuple(v["v"] for v in settings)
    bounds = [v["range"] for v in settings]
    planned = unpack_sleeves(packet, bounds)
    if not isfinite(increment) or increment <= 0:
        raise ValueError("Invalid positive edit increment")
    edited = tuple(
        min(hi, q + increment) if q > 1 else 1.0
        for q, (_, hi) in zip(planned, bounds, strict=True)
    )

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
        return result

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
    sender.add_argument(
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
    a = p.parse_args()
    spec = json.loads(a.pattern.read_text())
    design = load_yaml(a.design)["design"]
    if a.command == "encode":
        data = encode(spec, design, a.flags)
        with a.record.open("xb") as f:
            f.write(data)
        return
    repaired, edited = apply(
        spec, design, a.body, a.garment_id, a.record.read_bytes(), a.increment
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
