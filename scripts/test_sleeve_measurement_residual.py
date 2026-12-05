"""Repair localized sleeve fullness with one extra byte describing the intact measured seam ratios."""

import argparse
from copy import deepcopy
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from edit_matched_cap_intents import read
from enroll_independent_unilateral_gathers import split_candidates
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes, tag
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def nibble(measured, center, bounds):
    unit = (bounds[1] - 1) / (127 * 8)
    tick = round((measured - center) / unit)
    return tick + 7 if -7 <= tick <= 7 else 15


def register(a):
    previous = read(a.sixth / "protocol.json")
    if previous["positions"] != [1345, 1728] or previous["official_split"] != digest(
        a.split
    ):
        raise ValueError("Changed enrollment")
    hashes, ordered = split_candidates(a.freeze)
    if hashes != previous["manifests"] or len(ordered) != 1878:
        raise ValueError("Changed frozen ordering")
    split = read(a.split)
    blocked = {
        name.split("/")[-1] for key in ("validation", "training") for name in split[key]
    }
    official = set(split["test"])
    roster = []
    excluded = 0
    for gid in ordered[1728:]:
        folder = a.data.joinpath(*gid.split("__"))
        path = folder / (folder.name + "_design_params.yaml")
        design = load_yaml(path)["design"]
        if not design["left"]["enable_asym"]["v"]:
            continue
        if not all(
            v["sleeve"]["connect_ruffle"]["v"] > 1 for v in (design["left"], design)
        ):
            continue
        if folder.name in blocked or gid.replace("__", "/") not in official:
            excluded += 1
            continue
        roster.append({"gid": gid, "design": digest(path), "mask": "11"})
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "positions": [1729, len(ordered)],
            "excluded_official_split": excluded,
            "parent": digest(a.sixth / "protocol.json"),
            "manifests": hashes,
            "official_split": digest(a.split),
            "roster": roster,
            "code": digest(Path(__file__)),
        },
    )
    print("Eligible bilateral garments:", len(roster), flush=True)


def assess(a, rank, item):
    bounds, _, record = author_record(a.data, item)
    q = unpack_sleeves(record, bounds)
    source = prepare_actions(a.data, item)
    measured, _ = observed(source.source, fine=True)
    offsets = [nibble(r, c, b) for r, c, b in zip(measured, q, bounds, strict=True)]
    packet = record + bytes([16 * offsets[0] + offsets[1]])
    centers = unpack_sleeves(packet[:2], bounds)
    codes = divmod(packet[2], 16)
    original = [side_bytes(source.source, s) for s in SIDES]
    tags = bytes([16 * tag(original[0]) + tag(original[1])])
    # A same-size precision baseline uses two bilateral state bits and two eleven-bit amounts.
    ticks = [
        max(1, round(2047 * (v - 1) / (b[1] - 1)))
        for v, b in zip(source.declared, bounds, strict=True)
    ]
    wire = ((3 << 22) | (ticks[0] << 11) | ticks[1]).to_bytes(3, "big")
    word = int.from_bytes(wire, "big")
    fine = tuple(
        1 + ((word >> shift) & 2047) * (b[1] - 1) / 2047
        for shift, b in zip((11, 0), bounds, strict=True)
    )
    receipts = {"intact": source.declared}
    for i, side in enumerate(SIDES):
        lo, hi = bounds[i]
        near = max(
            lo,
            min(
                hi,
                q[i]
                + (0.45 if source.declared[i] <= q[i] else -0.45) * ((hi - lo) / 127),
            ),
        )
        for name, v in (("erased", 1.0), ("positive", 1.5), ("within_bin", near)):
            incoming = list(source.declared)
            incoming[i] = v
            receipts[side + "_" + name] = tuple(incoming)
    rows = []
    for arm, received in receipts.items():
        act = prepare_actions(a.data, item, received)
        inc = [side_bytes(act.incoming, s) for s in SIDES]
        same = [x == y for x, y in zip(original, inc, strict=True)]
        ratios, flags = observed(act.incoming, fine=True)
        local = [
            nibble(r, c, b) for r, c, b in zip(ratios, centers, bounds, strict=True)
        ]
        bounded = [v != 15 and v == w for v, w in zip(codes, local, strict=True)]
        for i, keep in enumerate(bounded):
            if (
                keep
                and abs(ratios[i] - measured[i])
                > (bounds[i][1] - 1) / (127 * 8) + 1e-12
            ):
                raise ValueError("Invalid accepted ratio bound")
        eq = unpack_sleeves(
            pack_sleeves("11", ratios, bounds, bilateral_bits=7), bounds
        )
        cell = [bool(f) and x == y for f, x, y in zip(flags, eq, q, strict=True)]
        tagged = [tag(x) == v for x, v in zip(inc, divmod(tags[0], 16), strict=True)]
        cache = {}
        for name, amount, keep, cost in (
            ("regenerate", q, [False, False], 2),
            ("measured_cell", q, cell, 2),
            ("precision_11", fine, [False, False], len(wire)),
            ("tag", q, tagged, 3),
            (
                "tag_state",
                q,
                [t and bool(f) for t, f in zip(tagged, flags, strict=True)],
                3,
            ),
            ("tag_cell", q, [t and v for t, v in zip(tagged, cell, strict=True)], 3),
            ("measured_residual", centers, bounded, len(packet)),
            ("exact_match", q, same, None),
        ):
            key = amount, tuple(keep)
            if key not in cache:
                fixed = act.incoming if all(keep) else deepcopy(act.candidate(amount))
                if not all(keep) and fixed is not None:
                    for i, side in enumerate(SIDES):
                        if keep[i]:
                            for half in ("f", "b"):
                                k = f"{side}_sleeve_{half}"
                                fixed["pattern"]["panels"][k] = deepcopy(
                                    act.incoming["pattern"]["panels"][k]
                                )
                edited = (
                    relative(fixed, act.draft(amount), act.draft(act.future(amount)))
                    if fixed is not None
                    else None
                )
                rp, ep = metric(fixed, act.source), metric(edited, act.target)
                saved = sum(
                    same[i]
                    and fixed is not None
                    and side_bytes(fixed, s) == original[i]
                    for i, s in enumerate(SIDES)
                )
                cache[key] = (rp, ep, saved)
            rp, ep, saved = cache[key]
            rows.append(
                {
                    "rank": rank,
                    "arm": arm,
                    "method": name,
                    "bytes": cost,
                    "overflow_sides": sum(v == 15 for v in codes),
                    "intact_sides": sum(same),
                    "intact_preserved": saved,
                    "changed_copied": sum(
                        k and not v for k, v in zip(keep, same, strict=True)
                    ),
                    "joint": int(rp["full"] and ep["full"]),
                    "repair_mm": rp["sleeve_mm"],
                    "edit_mm": ep["sleeve_mm"],
                    "edit_cap_mm": ep["cap_mm"],
                }
            )
    return rows


def grade(a):
    plan = a.cohort / "protocol.json"
    cohort = read(plan)
    if cohort["positions"] not in ([961, 1344], [1345, 1728], [1729, 1878]) or (
        "code" in cohort and cohort["code"] != digest(Path(__file__))
    ):
        raise ValueError("Changed trial")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "rule": digest(Path(__file__)),
            "range": [-7, 7],
            "subticks": 8,
            "selection": "all bilateral",
            "arms": 7,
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
    if rows:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(required=True)
    for fn, keys in (
        (register, ("freeze", "data", "split", "sixth", "out")),
        (grade, ("data", "cohort", "out")),
    ):
        sp = subs.add_parser(fn.__name__)
        for k in keys:
            sp.add_argument(k, type=Path)
        sp.set_defaults(fn=fn)
    args = p.parse_args()
    args.fn(args)
