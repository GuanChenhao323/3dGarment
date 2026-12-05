"""Check a registered roster prefix directly from completed geometry shards, before CAD scoring."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record, receive, request, requested
from localize_sleeve_damage import digest
from refine_one_byte_sleeves import refinement
from score_mixed_sleeve_query_budget import ARMS
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_one_byte_sleeve_handoff import decode
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import unpack_sleeves


def run(a):
    plan = a.cohort / "protocol.json"
    roster = read(plan)["roster"]
    if not 1 <= a.grade_from <= a.first or (not a.grade and a.grade_from != 1):
        raise ValueError("Invalid native grading range")
    if not 1 <= a.first <= len(roster) or read(a.geometry / "protocol.json")[
        "cohort"
    ] != digest(plan):
        raise ValueError("Invalid enrolled prefix")
    base, extras, ranges, references = bytearray(), {}, [], []
    obs = {arm: [] for arm in ARMS}
    for i, item in enumerate(roster[: a.first]):
        bounds, packet, p = author_record(a.data, item)
        base.extend(packet)
        if base[-1] >= 127:
            extras[i] = refinement(p)
        references.append(unpack_sleeves(p, bounds))
        ranges.append(bounds)
        shard = table(a.geometry / f"r{i + 1:03}.csv")
        for arm in ARMS:
            (g,) = [
                r
                for r in shard
                if r["arm"] == arm and r["method"] == "component_graph_mesh"
            ]
            if int(g["rank"]) != i + 1 or g["source_mask"] != item["mask"]:
                raise ValueError("Mismatched geometry observation")
            obs[arm].append(g)
    rows = []
    for arm, g in obs.items():
        bitmap = request(base, g)
        selected = requested(base, bitmap)
        response = b"".join(extras[i] for i in selected)
        decoded = receive(base, bitmap, response, ranges, g)
        for i, (b, ref, z, geo, bounds) in enumerate(
            zip(base, references, decoded, g, ranges, strict=True)
        ):
            hint = (
                tuple(float(geo[k]) for k in ("left_q", "right_q"))
                if int(geo["returned"])
                else None
            )
            initial = decode(bytes([b]), bounds, "modulo", hint)
            rows.append(
                {
                    "rank": i + 1,
                    "arm": arm,
                    "source_mask": geo["source_mask"],
                    "geometric_mask": geo["selected"],
                    "base_exact": int(ref == initial),
                    "requested": int(i in selected),
                    "refined_exact": int(ref == z),
                    "left_error": z[0] - ref[0],
                    "right_error": z[1] - ref[1],
                    "batch_base": len(base),
                    "batch_bitmap": len(bitmap),
                    "batch_reply": len(response),
                }
            )
            if a.grade and i + 1 >= a.grade_from:
                received = (1.0, 1.0) if arm == "plain" else (1.5, 1.5)
                actions = prepare_actions(a.data, roster[i], received)
                for method, pair in (("base", initial), ("exchange", z), ("full", ref)):
                    fix, edit = actions.grade(pair)
                    rows[-1].update(
                        {
                            method + "_repair": fix["full"],
                            method + "_edit": edit["full"],
                            method + "_repair_mm": fix["sleeve_mm"],
                            method + "_edit_mm": edit["sleeve_mm"],
                            method + "_edit_cap_mm": edit["cap_mm"],
                        }
                    )
    if a.grade:
        rows = [r for r in rows if r["rank"] >= a.grade_from]
    atomic_table(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "geometry", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", type=int, required=True)
    p.add_argument(
        "--grade-from",
        type=int,
        default=1,
        help="First enrolled rank whose CAD outputs need scoring.",
    )
    p.add_argument(
        "--grade",
        action="store_true",
        help="Execute repair and editing on the received native paper.",
    )
    run(p.parse_args())
