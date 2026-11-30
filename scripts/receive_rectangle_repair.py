"""Store a compact CAD import record and repair a later received drawing without the source."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair, require_topology
from fit_rectangle_seam_constraints import disk_editor
from project_marked_rectangle import project_panels
from repair_rectangular_panels import repair, save_panel_marks
from route_rectangle_projection import receipt_signals
from score_repair_geometry import samples
from test_frozen_seam_memory import parsed
from test_seams_after_coordinate_repair import coordinate_mode, outcomes
from test_vertex_check_records import apply, blocks, checks, coords
from sewable.gen.schema import text_to_pattern


class IncompatibleRecord(ValueError):
    """The archive belongs to a different design or cut representation."""


def context(geom, design):
    raw = text_to_pattern("{}", geometry_text=json.dumps(geom))[0]
    if raw.meta["rejected"] or not raw.panels or not design:
        raise ValueError("Expected a named pattern with valid geometry")
    groups = blocks(raw.panels, False)
    mode = coordinate_mode(raw)
    order = 0 if mode == "untouched" else int(mode[-1])
    marks = save_panel_marks(geom)
    panels = [
        (n, len(p.vertices), p.endpoints, [e.kind for e in p.edges])
        for n, p in sorted(raw.panels.items())
    ]
    seams = sorted((s.a, s.b, s.flip) for s in raw.stitches)
    frame = json.dumps(
        [design, panels, seams, sorted(marks)], separators=(",", ":")
    ).encode()
    return raw, groups, order, marks, b"RCR1" + hashlib.sha256(frame).digest()[:16]


def encode_with_cost(geom, design):
    raw, groups, order, marks, header = context(geom, design)
    value = 0
    if order:
        for refs in groups:
            for x in checks(coords(raw, refs), order).flat:
                value = (value << 5) + int(x)
    for n in sorted(marks):
        value = (value << 1) + int(marks[n])
    bits = 10 * len(groups) * order + len(marks)
    return header + value.to_bytes((bits + 7) // 8, "big"), bits


def encode(geom, design):
    return encode_with_cost(geom, design)[0]


def receive(geom, design, record, prediction, editor):
    raw, groups, order, eligible, header = context(geom, design)
    nbits = 10 * order * len(groups) + len(eligible)
    if not record.startswith(header) or len(record) != len(header) + (nbits + 7) // 8:
        raise IncompatibleRecord("Different design, topology or record length")
    payload = int.from_bytes(record[len(header) :], "big")
    if payload.bit_length() > nbits:
        raise ValueError("Nonzero padding")
    marks = {}
    for name in sorted(eligible, reverse=True):
        marks[name] = bool(payload & 1)
        payload >>= 1
    numbers = []
    for _ in range(2 * order * len(groups)):
        v = payload & 31
        if v == 31:
            raise ValueError("Invalid coordinate residue")
        numbers.append(v)
        payload >>= 5
    saved = (
        np.array(numbers[::-1], dtype=np.int64).reshape(len(groups), order, 2)
        if order
        else []
    )
    mid = apply(raw, saved, groups, order)[0] if order else raw
    routed = receipt_signals(mid, marks, groups, saved, order)["either"]
    model = text_to_pattern(prediction, geometry_text=json.dumps(geom))[0]
    if model.meta["rejected"]:
        raise ValueError("Invalid prediction")
    require_topology(raw, model)
    if not np.allclose(samples(raw), samples(model), atol=1e-6, rtol=0):
        raise ValueError("Different predicted input geometry")
    keys = {pair(s.a, s.b) for s in raw.stitches}
    decisions = outcomes(mid, parsed({"text": prediction}), keys)
    method = ("four" if routed else "single") if editor == "routed" else editor
    action = {"single": repair, "four": project_panels, "fit": disk_editor()}[
        method
    ]
    result, moves = action(mid, decisions, marks)
    return result, dict(
        editor=method,
        record_bytes=len(record),
        fixed_header_bytes=len(header),
        payload_bits=nbits,
        edited_panels=len(moves),
    )


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("record", "repair"):
        cli = sub.add_parser(mode)
        cli.add_argument("geometry", type=Path)
        cli.add_argument("--design", required=True)
        cli.add_argument("-o", "--out", required=True, type=Path)
        if mode == "repair":
            cli.add_argument("--record", type=Path, required=True)
            cli.add_argument("--prediction", type=Path, required=True)
            cli.add_argument(
                "--editor",
                choices=("routed", "single", "four", "fit"),
                default="routed",
            )
    a = p.parse_args(args)
    geom = json.loads(a.geometry.read_bytes())
    if a.mode == "record":
        data, bits = encode_with_cost(geom, a.design)
        info = {"record_bytes": len(data), "payload_bits": bits}
    else:
        pattern, info = receive(
            geom, a.design, a.record.read_bytes(), a.prediction.read_text(), a.editor
        )
        data = (json.dumps(pattern.to_json(), allow_nan=False) + "\n").encode()
    with a.out.open("xb") as f:
        f.write(data)
    return info


if __name__ == "__main__":
    print(json.dumps(main()))
