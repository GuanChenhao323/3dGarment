"""Test source-side precision decisions on registered synthetic variants near rounding boundaries."""

import argparse
from math import floor
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from check_unilateral_source_collisions import replace_side
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_mixed_sleeve_query_budget import ARMS
from screen_unilateral_record_precision import escape, unpack_escape
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_one_byte_sleeve_handoff import decode, encode
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative


def move(a, paper, before, after):
    if paper is None or before == after:
        return paper
    return relative(paper, a.draft(before), a.draft(after))


def grade(a, incoming, received, decoded, truth, target):
    fixed = move(a, incoming, received, decoded)
    edited = move(a, fixed, decoded, a.future(decoded))
    return metric(fixed, truth), metric(edited, target)


def score_case(a, mask, rank):
    side = mask.index("1")
    hi = a.bounds[side][1]
    tick = min(62, max(1, floor(63 * (a.declared[side] - 1) / (hi - 1))))
    result = []
    for label, offset in (("grid", 0.0), ("below", 0.49), ("above", 0.51)):
        truth = list(a.declared)
        truth[side] = 1 + (tick + offset) * (hi - 1) / 63
        truth = tuple(truth)
        paper = move(a, a.source, a.declared, truth)
        target = move(a, paper, truth, a.future(truth))
        if paper is None or target is None:
            raise ValueError("Unsupported synthetic author intervention")
        base = encode(mask, truth, a.bounds, "modulo")
        q6 = decode(base, a.bounds, "modulo", None)
        repair, edit = grade(a, paper, truth, q6, paper, target)
        extra = not (repair["full"] and edit["full"])
        packet = escape(side, truth[side], a.bounds) if extra else base
        decoded = unpack_escape(packet, a.bounds) if extra else q6
        for arm, received in zip(ARMS, ((1.0, 1.0), (1.5, 1.5)), strict=True):
            damaged = move(a, paper, truth, received)
            incoming = paper
            for i, s in enumerate(SIDES):
                if received[i] != truth[i]:
                    incoming = (
                        replace_side(incoming, damaged, s)
                        if incoming is not None and damaged is not None
                        else None
                    )
            r, e = grade(a, incoming, received, q6, paper, target)
            f, g = (
                grade(a, incoming, received, decoded, paper, target)
                if extra
                else (r, e)
            )
            result.append(
                {
                    "rank": rank,
                    "source_mask": mask,
                    "variant": label,
                    "arm": arm,
                    "six_tick_lower": tick,
                    "bytes": len(packet),
                    "author_repair": repair["full"],
                    "author_edit": edit["full"],
                    "six_repair": r["full"],
                    "six_edit": e["full"],
                    "six_edit_mm": e["sleeve_mm"],
                    "six_cap_mm": e["cap_mm"],
                    "sent_repair": f["full"],
                    "sent_edit": g["full"],
                    "sent_edit_mm": g["sleeve_mm"],
                    "sent_cap_mm": g["cap_mm"],
                }
            )
    return result


def run(a):
    plan = a.cohort / "protocol.json"
    natural = a.screen / "protocol.json"
    recorded = read(natural)
    if (
        recorded["cohort"] != digest(plan)
        or recorded["code"]
        != digest(Path(__file__).with_name("screen_unilateral_record_precision.py"))
        or recorded["input_scores"]
    ):
        raise ValueError("Expected the independent natural sender check")
    roster = read(plan)["roster"]
    ranks = [n for n, item in enumerate(roster, 1) if item["mask"] in ("10", "01")]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "natural_screen": digest(natural),
            "ranks": ranks,
            "offset_ticks": [0, 0.49, 0.51],
            "lower_tick": "floor of authored tick, clipped to 1..62",
            "interventions": "same authored side, same native template and seed; both registered receipt substitutions",
            "code": digest(Path(__file__)),
        },
    )
    rows = []
    for n in ranks:
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            item = roster[n - 1]
            actions = prepare_actions(a.data, item)
            atomic_table(dest, score_case(actions, item["mask"], n))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "screen", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
