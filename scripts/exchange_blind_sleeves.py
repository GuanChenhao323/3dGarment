"""Run a bilateral sleeve handoff with separate sender and receiver inputs."""

import argparse
import json
from copy import deepcopy
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_frozen_native_side_intents import SIDES
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from register_paired_sleeve_bodies import load_yaml
from restore_marked_sleeve_curves import cap_refs
from test_blind_sleeve_displacements import receive
from test_equal_length_cap_histories import front, sign
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.cap_handoff import pack_cap_controls, restore_cap_controls
from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_measurement import pack_shape_pair
from sewable.core.sleeve_record import unpack_sleeves


def leaves(design):
    if not design["left"]["enable_asym"]["v"]:
        raise ValueError("Expected independently drafted left and right sleeves")
    return [section["sleeve"]["connect_ruffle"] for section in (design["left"], design)]


def shared(a):
    design = load_yaml(a.design)["design"]
    for leaf in leaves(design):
        del leaf["v"]
    with a.out.open("x", encoding="utf8") as f:
        json.dump(
            {"format": "bilateral-sleeve-v1", "gid": a.gid, "design": design},
            f,
            sort_keys=True,
            allow_nan=False,
        )


def prefix(src, design):
    slots = leaves(design)
    return pack_shape_pair(
        tuple(x["v"] for x in slots),
        observed(src, fine=True)[0],
        tuple(sign(src, s) for s in SIDES),
        tuple(x["range"] for x in slots),
    )


def pack(a):
    wire = prefix(read(a.source), load_yaml(a.design)["design"])
    with a.out.open("xb") as f:
        f.write(wire)


def template(config, body):
    if config["format"] != "bilateral-sleeve-v1":
        raise ValueError("Unknown sleeve template format")
    slots = leaves(config["design"])
    if any("v" in leaf for leaf in slots):
        raise ValueError("The shared template must omit both source fullness values")
    bounds = tuple(x["range"] for x in slots)

    @cache
    def draft(q):
        template = deepcopy(config["design"])
        for leaf, amount in zip(leaves(template), q, strict=True):
            leaf["v"] = amount
        return draft_design(config["gid"], body.parent, template, body_file=body)

    return bounds, draft


def handles(doc):
    return [front(doc, s)["params"] for s in SIDES]


def chords(doc):
    p = load_garmentcode(doc)
    refs = cap_refs(p)
    return tuple(p.edge(refs[f"{s}_sleeve_f"]).chord() for s in SIDES)


def pack_controls(a):
    src = read(a.source)
    design = load_yaml(a.design)["design"]
    wire = prefix(src, design)
    config = read(a.shared)
    for leaf in leaves(design):
        del leaf["v"]
    if design != config["design"]:
        raise ValueError(
            "Shared template differs from the author's remaining design settings"
        )
    bounds, draft = template(config, a.body)
    anchor = draft(unpack_sleeves(wire[:2], bounds))
    wire += pack_cap_controls(handles(src), handles(anchor), chords(src))
    with a.out.open("xb") as f:
        f.write(wire)


def apply(a):
    bounds, draft = template(read(a.shared), a.body)
    wire = a.packet.read_bytes()
    if len(wire) < 3 or wire[0] >> 6:
        raise ValueError("Invalid bilateral sleeve record")
    q = unpack_sleeves(wire[:2], bounds)
    fixed, edited, _, _ = receive(
        wire[:3], read(a.incoming), bounds, draft, "measured_ratio"
    )
    if len(wire) > 3 and fixed is not None:
        anchor = draft(q)
        decoded, keep = restore_cap_controls(
            wire[3:], handles(fixed), handles(anchor), chords(fixed)
        )
        fixed = deepcopy(fixed)
        for side, cs, k in zip(SIDES, decoded, keep, strict=True):
            if not k:
                front(fixed, side)["params"] = cs.tolist()
        future = tuple(
            min(bound[1], v + 0.05) for v, bound in zip(q, bounds, strict=True)
        )
        edited = relative(fixed, anchor, draft(future))
    if fixed is None or edited is None:
        raise ValueError("The received topology cannot support this repair and edit")
    if a.out.exists():
        raise FileExistsError(a.out)
    with TemporaryDirectory(dir=a.out.parent) as tmp:
        result = Path(tmp) / "result"
        result.mkdir()
        for name, doc in (("repair", fixed), ("edit", edited)):
            (result / f"{name}.json").write_text(
                json.dumps(doc, allow_nan=False), encoding="utf8"
            )
        result.rename(a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(required=True)
    q = subs.add_parser(
        "shared", help="Prepare a reusable template with both fullness values removed"
    )
    q.add_argument("gid")
    q.add_argument("design", type=Path)
    q.add_argument("out", type=Path)
    q.set_defaults(fn=shared)
    for fn, keys in (
        (pack, ("source", "design", "out")),
        (pack_controls, ("source", "design", "shared", "body", "out")),
        (apply, ("incoming", "packet", "shared", "body", "out")),
    ):
        q = subs.add_parser(fn.__name__)
        for key in keys:
            q.add_argument(key, type=Path)
        q.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)
