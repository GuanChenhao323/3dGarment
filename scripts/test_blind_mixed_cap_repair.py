"""Decode mixed fullness/shape faults on both sleeves without revealing the corrupted side or amplitude."""

import argparse
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from check_unilateral_source_collisions import replace_side
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_equal_length_cap_histories import reflect, sign
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes, tag
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.sleeve_measurement import (
    pack_measured_pair,
    pack_precise_pair,
    read_measured_pair,
    read_precise_pair,
)
from sewable.core.sleeve_record import unpack_sleeves


def short_offset(r, q, bounds):
    step = (bounds[1] - 1) / (127 * 4)
    offset = round((r - q) / step)
    return offset + 3 if -3 <= offset <= 3 else 7


def records(src, bounds, declared):
    ratios, _ = observed(src, fine=True)
    measured = pack_measured_pair(declared, ratios, bounds)
    q = unpack_sleeves(measured[:2], bounds)
    offsets = [
        (sign(src, s) << 3) | short_offset(r, center, bound)
        for s, r, center, bound in zip(SIDES, ratios, q, bounds, strict=True)
    ]
    tags = [tag(side_bytes(src, s)) for s in SIDES]
    return {
        "template": measured[:2],
        "measured": measured,
        "shape_offset": measured[:2] + bytes([16 * offsets[0] + offsets[1]]),
        "tag": measured[:2] + bytes([16 * tags[0] + tags[1]]),
        "precision_11": pack_precise_pair(declared, bounds),
    }


def decode(method, wire, incoming, ratios, flags, bounds, draft):
    """Receiver sees the cut, packet and executable template with its two fullness slots blank."""
    if method == "precision_11":
        q, keep = read_precise_pair(wire, ratios, flags, bounds)
    else:
        q = unpack_sleeves(wire[:2], bounds)
    if method == "measured":
        _, keep = read_measured_pair(wire, ratios, bounds)
    anchor = draft(q)
    fixed = incoming
    for i, side in enumerate(SIDES):
        if method in ("precision_11", "measured"):
            rebuild = not keep[i]
        elif method == "template":
            rebuild = True
        elif method == "shape_offset":
            code = divmod(wire[-1], 16)[i]
            ref = code & 7
            rebuild = ref == 7 or ref != short_offset(ratios[i], q[i], bounds[i])
        elif method == "tag":
            ref = divmod(wire[-1], 16)[i]
            rebuild = tag(side_bytes(fixed, side)) != ref
            if rebuild:
                flipped = reflect(fixed, side)
                if tag(side_bytes(flipped, side)) == ref:
                    fixed, rebuild = flipped, False
        else:
            raise ValueError("Unknown method")
        if rebuild:
            fixed = replace_side(fixed, anchor, side)
            if fixed is None:
                return None, None
        if method == "shape_offset" and sign(fixed, side) != (code >> 3):
            fixed = reflect(fixed, side)
        if method == "tag" and rebuild and tag(side_bytes(fixed, side)) != ref:
            flipped = reflect(fixed, side)
            if tag(side_bytes(flipped, side)) == ref:
                fixed = flipped
    future = tuple(min(b[1], x + 0.05) for b, x in zip(bounds, q, strict=True))
    return fixed, relative(fixed, anchor, draft(future))


def flip_mask(doc, mask):
    for bit, side in zip(mask, SIDES, strict=True):
        if bit == "1":
            doc = reflect(doc, side)
    return doc


def assess(data, rank, item):
    act = prepare_actions(data, item)
    declared = act.declared
    before = act.draft(declared)
    after = act.draft(act.future(declared))
    arms = {
        "intact": (declared, "00"),
        "left_shape": (declared, "10"),
        "right_shape": (declared, "01"),
        "left_erased": ((1.0, declared[1]), "00"),
        "right_positive": ((declared[0], 1.5), "00"),
        "both_amount_and_shape": ((1.0, 1.5), "11"),
    }
    cuts = {
        qs: act.source if qs == declared else prepare_actions(data, item, qs).incoming
        for qs in dict.fromkeys(qs for qs, _ in arms.values())
    }
    rows = []
    for history in ("00", "11"):
        src = flip_mask(act.source, history)
        target = relative(src, before, after)
        packets = records(src, act.bounds, declared)
        for arm, (qs, damage) in arms.items():
            net = "".join(
                str(int(h != d)) for h, d in zip(history, damage, strict=True)
            )
            incoming = flip_mask(cuts[qs], net)
            ratios, flags = observed(incoming, fine=True)
            intact = [side_bytes(src, s) == side_bytes(incoming, s) for s in SIDES]
            for method, wire in packets.items():
                fixed, edited = decode(
                    method, wire, incoming, ratios, flags, act.bounds, act.draft
                )
                rp, ep = metric(fixed, src), metric(edited, target)
                rows.append(
                    {
                        "rank": rank,
                        "history": history,
                        "arm": arm,
                        "method": method,
                        "bytes": len(wire),
                        "intact_sides": sum(intact),
                        "intact_preserved": sum(
                            ok
                            and fixed is not None
                            and side_bytes(fixed, s) == side_bytes(src, s)
                            for ok, s in zip(intact, SIDES, strict=True)
                        ),
                        "returned": int(fixed is not None and edited is not None),
                        "joint": int(rp["full"] and ep["full"]),
                        "repair_mm": rp["sleeve_mm"],
                        "edit_mm": ep["sleeve_mm"],
                    }
                )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    cohort = read(plan)
    if cohort["positions"] not in ([1345, 1728], [1729, 1878]):
        raise ValueError("Wrong participant window")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "selection": "each bilateral design",
            "blind_to": ["side", "amplitude", "history", "fault"],
            "four_bit_side_payload": "orientation, followed by three-bit signed offset with overflow",
        },
    )
    rows = []
    for rank, item in enumerate(cohort["roster"], 1):
        if item["mask"] != "11":
            continue
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            atomic_table(dest, assess(a.data, rank, item))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
