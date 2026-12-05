"""Veto a matching short panel tag when the received geometry contradicts the source record."""

import argparse
from copy import deepcopy
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes, tag
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def assess(a, n, item):
    bounds, _, packet = author_record(a.data, item)
    q = unpack_sleeves(packet, bounds)
    source = prepare_actions(a.data, item)
    raw = [side_bytes(source.source, k) for k in SIDES]
    stamp = bytes([(tag(raw[0]) << 4) | tag(raw[1])])
    receipts = {"intact": source.declared}
    for i, side in enumerate(SIDES):
        for name, v in (("erased", 1.0), ("positive", 1.5)):
            incoming = list(source.declared)
            incoming[i] = v
            receipts[side + "_" + name] = tuple(incoming)
    rows = []
    for arm, received in receipts.items():
        act = prepare_actions(a.data, item, received)
        incoming = [side_bytes(act.incoming, k) for k in SIDES]
        same = [a == b for a, b in zip(raw, incoming, strict=True)]
        match = [
            tag(z) == k for z, k in zip(incoming, divmod(stamp[0], 16), strict=True)
        ]
        amounts, flags = observed(act.incoming, fine=True)
        levels = unpack_sleeves(
            pack_sleeves("11", amounts, bounds, bilateral_bits=7), bounds
        )
        cell = [
            bool(f) and orig == cur
            for f, orig, cur in zip(flags, q, levels, strict=True)
        ]
        base = act.candidate(q)
        cache = {}
        for method, keep in (
            ("regenerate", [False] * 2),
            ("measured_cell", cell),
            ("tag", match),
            ("tag_state", [k and bool(f) for k, f in zip(match, flags, strict=True)]),
            ("tag_cell", [k and f for k, f in zip(match, cell, strict=True)]),
            ("exact_match", same),
        ):
            choice = tuple(keep)
            if choice not in cache:
                fixed = deepcopy(base)
                if all(keep):
                    fixed = act.incoming
                elif fixed is not None:
                    for i, side in enumerate(SIDES):
                        if keep[i]:
                            for half in ("f", "b"):
                                k = f"{side}_sleeve_{half}"
                                fixed["pattern"]["panels"][k] = deepcopy(
                                    act.incoming["pattern"]["panels"][k]
                                )
                edited = (
                    relative(fixed, act.draft(q), act.draft(act.future(q)))
                    if fixed is not None
                    else None
                )
                rp, ep = metric(fixed, act.source), metric(edited, act.target)
                saved = sum(
                    same[i] and fixed is not None and side_bytes(fixed, side) == raw[i]
                    for i, side in enumerate(SIDES)
                )
                cache[choice] = rp, ep, saved
            rp, ep, saved = cache[choice]
            rows.append(
                {
                    "rank": n,
                    "arm": arm,
                    "method": method,
                    "intact_sides": sum(same),
                    "intact_preserved": saved,
                    "changed_copied": sum(
                        k and not v for k, v in zip(keep, same, strict=True)
                    ),
                    "bytes": None
                    if method == "exact_match"
                    else len(packet) + int(method.startswith("tag")),
                    "joint": int(rp["full"] and ep["full"]),
                    "repair_mm": rp["sleeve_mm"],
                    "edit_mm": ep["sleeve_mm"],
                    "cap_mm": ep["cap_mm"],
                }
            )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    cohort = read(plan)
    if cohort["positions"] not in ([961, 1344], [1345, 1728]):
        raise ValueError("Unknown evaluation window")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "rule": digest(Path(__file__)),
            "selection": "all bilateral in enrollment order",
            "substitutions": [1.0, 1.5],
        },
    )
    rows = []
    for n, item in enumerate(cohort["roster"], 1):
        if item["mask"] != "11":
            continue
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            atomic_table(dest, assess(a, n, item))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
