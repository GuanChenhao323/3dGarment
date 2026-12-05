"""Compare four packet types with the same blind geometry displacement and candidate orientations."""

import argparse
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from check_unilateral_source_collisions import replace_side
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_blind_mixed_cap_repair import flip_mask, records, short_offset
from test_blind_sleeve_displacements import clip
from test_equal_length_cap_histories import reflect, sign
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes, tag
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.sleeve_measurement import read_measured_pair, read_precise_pair
from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def candidate(kind, wire, incoming, bounds, draft, ratios, flags):
    codes = divmod(wire[-1], 16)
    if kind == "precision_11":
        q, keep = read_precise_pair(wire, ratios, flags, bounds)
    elif kind == "measured":
        q, keep = read_measured_pair(wire, ratios, bounds)
    else:
        q = unpack_sleeves(wire[:2], bounds)
        if kind == "shape_offset":
            keep = tuple(
                (c & 7) != 7 and (c & 7) == short_offset(r, x, b)
                for c, r, x, b in zip(codes, ratios, q, bounds, strict=True)
            )
        elif kind == "template":
            cell = unpack_sleeves(
                pack_sleeves("11", ratios, bounds, bilateral_bits=7), bounds
            )
            keep = tuple(
                bool(f) and x == y for f, x, y in zip(flags, cell, q, strict=True)
            )
        elif kind == "tag":
            keep = []
            for s, c in zip(SIDES, codes, strict=True):
                if tag(side_bytes(incoming, s)) == c:
                    keep.append(True)
                else:
                    alt = reflect(incoming, s)
                    match = tag(side_bytes(alt, s)) == c
                    if match:
                        incoming = alt
                    keep.append(match)
        else:
            raise ValueError("Unknown packet")
    guess = tuple(
        center if retain else clip(r, b)
        for center, retain, r, b in zip(q, keep, ratios, bounds, strict=True)
    )
    anchor = draft(q)
    received_template = draft(guess)
    parity = [sign(incoming, s) != sign(received_template, s) for s in SIDES]
    fixed = incoming
    if not all(keep):
        neutral = incoming
        for s, p, k in zip(SIDES, parity, keep, strict=True):
            if p and not k:
                neutral = reflect(neutral, s)
        corrected = relative(neutral, received_template, anchor)
        if corrected is None:
            return q, None, keep, parity
        for s, k in zip(SIDES, keep, strict=True):
            if not k:
                fixed = replace_side(fixed, corrected, s)
    return q, fixed, keep, parity


def orient(kind, policy, wire, raw, anchor, keep, parity):
    fixed = raw
    for s, c, k, p in zip(SIDES, divmod(wire[-1], 16), keep, parity, strict=True):
        if kind == "shape_offset":
            desired = c >> 3
        elif kind == "tag":
            if k or tag(side_bytes(fixed, s)) == c:
                continue
            alt = reflect(fixed, s)
            if tag(side_bytes(alt, s)) == c:
                fixed = alt
                continue
            desired = sign(anchor, s) ^ (policy == "preserve" and p)
        else:
            desired = sign(anchor, s) ^ (policy == "preserve" and p)
        if sign(fixed, s) != desired:
            fixed = reflect(fixed, s)
    return fixed


def evaluate(data, item, rank, expected):
    act = prepare_actions(data, item)
    qsrc = act.declared
    start = act.draft(qsrc)
    end = act.draft(act.future(qsrc))
    arms = {
        "intact": (qsrc, "00"),
        "left_shape": (qsrc, "10"),
        "right_shape": (qsrc, "01"),
        "left_erased": ((1.0, qsrc[1]), "00"),
        "right_positive": ((qsrc[0], 1.5), "00"),
        "both_amount_and_shape": ((1.0, 1.5), "11"),
    }
    cuts = {
        qs: act.source if qs == qsrc else prepare_actions(data, item, qs).incoming
        for qs in dict.fromkeys(qs for qs, _ in arms.values())
    }
    rows = []
    for history in ("00", "11"):
        src = flip_mask(act.source, history)
        target = relative(src, start, end)
        packets = records(src, act.bounds, qsrc)
        for arm, (qs, damage) in arms.items():
            inc = flip_mask(
                cuts[qs],
                "".join(str(int(x != y)) for x, y in zip(history, damage, strict=True)),
            )
            ratios, flags = observed(inc, fine=True)
            intact = [side_bytes(inc, s) == side_bytes(src, s) for s in SIDES]
            for kind, wire in packets.items():
                q, raw, keep, parity = candidate(
                    kind, wire, inc, act.bounds, act.draft, ratios, flags
                )
                for policy in (
                    ("encoded",) if kind == "shape_offset" else ("preserve", "template")
                ):
                    fixed = (
                        orient(kind, policy, wire, raw, act.draft(q), keep, parity)
                        if raw is not None
                        else None
                    )
                    edited = (
                        relative(fixed, act.draft(q), act.draft(act.future(q)))
                        if fixed is not None
                        else None
                    )
                    rp, ep = metric(fixed, src), metric(edited, target)
                    joint = int(rp["full"] and ep["full"])
                    if kind == "shape_offset":
                        old = expected[history, arm]
                        if int(old["joint"]) != joint or any(
                            abs(float(old[key]) - v) > 1e-7
                            for key, v in (
                                ("repair_mm", rp["sleeve_mm"]),
                                ("edit_mm", ep["sleeve_mm"]),
                            )
                        ):
                            raise ValueError(
                                "Displacement endpoint differs from frozen receiver"
                            )
                    rows.append(
                        {
                            "rank": rank,
                            "history": history,
                            "arm": arm,
                            "packet": kind,
                            "policy": policy,
                            "bytes": len(wire),
                            "intact_sides": sum(intact),
                            "intact_preserved": sum(
                                ok
                                and fixed is not None
                                and side_bytes(fixed, s) == side_bytes(src, s)
                                for ok, s in zip(intact, SIDES, strict=True)
                            ),
                            "joint": joint,
                            "repair_mm": rp["sleeve_mm"],
                            "edit_mm": ep["sleeve_mm"],
                        }
                    )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    if read(a.previous / "protocol.json")["plan"] != digest(plan):
        raise ValueError("Different displacement cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "previous": digest(a.previous / "protocol.json"),
            "policies": ["preserve relative orientation", "favor native template"],
            "operator": "measured incoming amplitude and source-relative displacement",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] != "11":
            continue
        old = {
            (r["history"], r["arm"]): r
            for r in table(a.previous / f"r{rank:03}.csv")
            if r["method"] == "measured_ratio"
        }
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            atomic_table(dest, evaluate(a.data, item, rank, old))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
