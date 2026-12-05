"""Blind estimation of the received fullness for a template displacement on the received paper."""

import argparse
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from check_unilateral_source_collisions import replace_side
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_blind_mixed_cap_repair import flip_mask, records, short_offset
from test_equal_length_cap_histories import reflect, sign
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.sleeve_record import unpack_sleeves


def clip(value, bounds):
    lo, hi = bounds
    if value <= lo + (hi - lo) / (2 * 127):
        return lo
    return max(lo, min(value, hi))


def receive(wire, incoming, bounds, draft, mode, *, known=None):
    if (known is not None) != (mode == "known_amount"):
        raise ValueError("Intervention is available only for the oracle control")
    q = unpack_sleeves(wire[:2], bounds)
    ratios, _ = observed(incoming, fine=True)
    codes = divmod(wire[-1], 16)
    restore = tuple(
        (k & 7) == 7 or (k & 7) != short_offset(r, c, b)
        for k, r, c, b in zip(codes, ratios, q, bounds, strict=True)
    )
    guess = tuple(
        clip(r, b) if replace else c
        for replace, r, c, b in zip(restore, ratios, q, bounds, strict=True)
    )
    if mode == "known_amount":
        guess = tuple(
            x if replace else c for x, replace, c in zip(known, restore, q, strict=True)
        )
    elif mode == "invert_template" and any(restore):
        for _ in range(2):
            measured, _ = observed(draft(guess), fine=True)
            guess = tuple(
                clip(x + r - z, b) if replace else c
                for x, r, z, b, replace, c in zip(
                    guess, ratios, measured, bounds, restore, q, strict=True
                )
            )
    elif mode not in ("invert_template", "measured_ratio"):
        raise ValueError("Unknown receipt estimator")
    fixed = incoming
    anchor = draft(q)
    if any(restore):
        base = draft(guess)
        neutral = incoming
        for i, side in enumerate(SIDES):
            if restore[i] and sign(neutral, side) != sign(base, side):
                neutral = reflect(neutral, side)
        corrected = relative(neutral, base, anchor)
        if corrected is None:
            return None, None, guess, restore
        for i, side in enumerate(SIDES):
            if restore[i]:
                fixed = replace_side(fixed, corrected, side)
    for side, k in zip(SIDES, codes, strict=True):
        if sign(fixed, side) != k >> 3:
            fixed = reflect(fixed, side)
    future = tuple(min(b[1], x + 0.05) for b, x in zip(bounds, q, strict=True))
    return fixed, relative(fixed, anchor, draft(future)), guess, restore


def trial(data, item, rank, prev):
    act = prepare_actions(data, item)
    declared = act.declared
    before, after = act.draft(declared), act.draft(act.future(declared))
    amounts = {
        "intact": (declared, "00"),
        "left_shape": (declared, "10"),
        "right_shape": (declared, "01"),
        "left_erased": ((1.0, declared[1]), "00"),
        "right_positive": ((declared[0], 1.5), "00"),
        "both_amount_and_shape": ((1.0, 1.5), "11"),
    }
    cuts = {
        v: act.source if v == declared else prepare_actions(data, item, v).incoming
        for v in dict.fromkeys(qs for qs, _ in amounts.values())
    }
    rows = []
    for history in ("00", "11"):
        src = flip_mask(act.source, history)
        target = relative(src, before, after)
        packet = records(src, act.bounds, declared)["shape_offset"]
        for arm, (qs, mask) in amounts.items():
            incoming = flip_mask(
                cuts[qs],
                "".join(str(int(h != d)) for h, d in zip(history, mask, strict=True)),
            )
            clean = [side_bytes(incoming, s) == side_bytes(src, s) for s in SIDES]
            absolute = prev[(str(rank), history, arm)]
            if sum(clean) != int(absolute["intact_sides"]):
                raise ValueError("Different receipts from absolute-template control")
            for mode in ("measured_ratio", "invert_template", "known_amount"):
                fixed, edited, guess, restore = receive(
                    packet,
                    incoming,
                    act.bounds,
                    act.draft,
                    mode,
                    known=qs if mode == "known_amount" else None,
                )
                rp, ep = metric(fixed, src), metric(edited, target)
                errors = [
                    abs(x - y) for x, y, k in zip(guess, qs, restore, strict=True) if k
                ]
                rows.append(
                    {
                        "rank": rank,
                        "history": history,
                        "arm": arm,
                        "method": mode,
                        "bytes": len(packet),
                        "rebuilt_sides": sum(restore),
                        "max_amount_error": max(errors, default=0.0),
                        "intact_sides": sum(clean),
                        "intact_preserved": sum(
                            k
                            and fixed is not None
                            and side_bytes(fixed, s) == side_bytes(src, s)
                            for k, s in zip(clean, SIDES, strict=True)
                        ),
                        "absolute_joint": absolute["joint"],
                        "joint": int(rp["full"] and ep["full"]),
                        "repair_mm": rp["sleeve_mm"],
                        "edit_mm": ep["sleeve_mm"],
                    }
                )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    previous = a.previous / "scores.csv"
    if read(a.previous / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Mismatched absolute-template comparison")
    prev = {
        (r["rank"], r["history"], r["arm"]): r
        for r in table(previous)
        if r["method"] == "shape_offset"
    }
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plan": digest(plan),
            "previous": digest(previous),
            "estimators": [
                "observed cap-to-armhole ratio",
                "two template residual corrections",
                "known intervention control",
            ],
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] != "11":
            continue
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            atomic_table(dest, trial(a.data, item, rank, prev))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
