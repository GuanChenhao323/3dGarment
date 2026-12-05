"""Test whether repair preserves the actual undamaged sleeve when only its partner changes."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def side_bytes(doc, side):
    panels = doc["pattern"]["panels"]
    pair = [panels[f"{side}_sleeve_{half}"] for half in ("f", "b")]
    return json.dumps(
        pair, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def tag(data):
    return hashlib.sha256(data).digest()[0] >> 4


def trial(a, item, rank):
    bounds, _, record = author_record(a.data, item)
    q = unpack_sleeves(record, bounds)
    source = prepare_actions(a.data, item)
    true = source.declared
    raw = [side_bytes(source.source, s) for s in SIDES]
    stamp = bytes([(tag(raw[0]) << 4) | tag(raw[1])])
    rows = []
    receipts = {"intact": true}
    for i, side in enumerate(SIDES):
        lo, hi = bounds[i]
        step = (hi - lo) / 127
        alternative = max(
            lo, min(hi, q[i] + (0.45 if true[i] <= q[i] else -0.45) * step)
        )
        near = list(true)
        near[i] = alternative
        if (
            near[i] == true[i]
            or pack_sleeves("11", near, bounds, bilateral_bits=7) != record
        ):
            raise ValueError("Invalid within-bin stress receipt")
        erased = list(true)
        erased[i] = 1.0
        receipts[side + "_erased"] = tuple(erased)
        receipts[side + "_within_bin"] = tuple(near)
    for arm, received in receipts.items():
        act = prepare_actions(a.data, item, received)
        if act.incoming is None:
            raise ValueError("Unsupported incoming cut")
        incoming = [side_bytes(act.incoming, s) for s in SIDES]
        untouched = [x == y for x, y in zip(raw, incoming, strict=True)]
        amounts, flags = observed(act.incoming, fine=True)
        encoded = unpack_sleeves(
            pack_sleeves("11", amounts, bounds, bilateral_bits=7), bounds
        )
        measured = [bool(flags[i]) and encoded[i] == q[i] for i in range(2)]
        tagged = [tag(incoming[i]) == v for i, v in enumerate(divmod(stamp[0], 16))]
        base = act.candidate(q)
        for method, keep in (
            ("regenerate", [False, False]),
            ("measured_cell", measured),
            ("four_bit_tag", tagged),
            ("exact_match", untouched),
        ):
            fixed = deepcopy(base)
            if all(keep):
                fixed = act.incoming
            elif fixed is not None:
                for i, side in enumerate(SIDES):
                    if keep[i]:
                        for half in ("f", "b"):
                            name = f"{side}_sleeve_{half}"
                            fixed["pattern"]["panels"][name] = deepcopy(
                                act.incoming["pattern"]["panels"][name]
                            )
            edited = (
                relative(fixed, act.draft(q), act.draft(act.future(q)))
                if fixed is not None
                else None
            )
            rp, ep = metric(fixed, act.source), metric(edited, act.target)
            rows.append(
                {
                    "rank": rank,
                    "arm": arm,
                    "method": method,
                    "bytes": None
                    if method == "exact_match"
                    else len(record) + (method == "four_bit_tag"),
                    "intact_sides": sum(untouched),
                    "intact_preserved": sum(
                        untouched[i]
                        and fixed is not None
                        and side_bytes(fixed, s) == raw[i]
                        for i, s in enumerate(SIDES)
                    ),
                    "changed_sides": 2 - sum(untouched),
                    "changed_copied": sum(
                        k and not u for k, u in zip(keep, untouched, strict=True)
                    ),
                    "repair": rp["full"],
                    "edit": ep["full"],
                    "joint": int(rp["full"] and ep["full"]),
                    "repair_mm": rp["sleeve_mm"],
                    "edit_mm": ep["sleeve_mm"],
                    "edit_cap_mm": ep["cap_mm"],
                }
            )
    return rows


def run(a):
    plan = read(a.cohort / "protocol.json")
    if plan["positions"] != [1345, 1728]:
        raise ValueError("Unexpected roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(a.cohort / "protocol.json"),
            "script": digest(Path(__file__)),
            "selection": "all bilateral designs in order",
            "amount_bits": 7,
            "tag_bits_per_side": 4,
            "near_offset": 0.45,
            "domain": "same native CAD panel serialization",
        },
    )
    rows = []
    for n, item in enumerate(plan["roster"], 1):
        if item["mask"] != "11":
            continue
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            atomic_table(dest, trial(a, item, n))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
