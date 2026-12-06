"""Look for equal receipts with incompatible future sleeve shapes on a locked roster."""

import argparse
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import scipy
from bound_ambiguous_native_histories import placed_separation
from derive_native_length_plateau import SLEEVE_SOURCE, sleeves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import canonical, observed_doc
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, lengths
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table

ROSTER = "8eb725ad410a24eae7029c3160c5f79f78ed9eda6756bf932a6d46309ed487a3"


def screen(data, rank, item):
    gid = item["gid"]
    folder = data.joinpath(*gid.split("__"))
    design = folder / (folder.name + "_design_params.yaml")
    if digest(design) != item["design"]:
        raise ValueError("Registered design has changed")
    cfg = load_yaml(design)["design"]
    lo, hi = cfg["left"]["sleeve"]["length"]["range"]
    grid = np.linspace(lo, hi, 9).tolist()

    @cache
    def cut(state, value):
        # Native failures are part of the enrolled denominator. Keep failure
        # details in the server console and their stage and class in the table.
        try:
            doc = draft_design(gid, folder, settings(cfg, state, value))
        except (ValueError, ArithmeticError, RuntimeError, AssertionError) as exc:
            print(rank, state, value, repr(exc), flush=True)
            return None, "draft_" + type(exc).__name__
        try:
            lengths(doc)
        except ValueError as exc:
            print(rank, state, value, repr(exc), flush=True)
            return None, "unavailable_sleeve_joins"
        return doc, ""

    rows = []
    for receipt in ("both", "plain"):
        groups = defaultdict(list)
        failures = set()
        for v in grid:
            doc, why = cut(receipt, v)
            if why:
                failures.add(why)
            else:
                groups[canonical(observed_doc(doc, True))].append(v)
        repeated = [g for g in groups.values() if len(g) > 1]
        verified = sum(map(len, groups.values()))
        for side in SIDES:
            for idx, group in enumerate(repeated or [[]]):
                row = {
                    "rank": rank,
                    "receipt": receipt,
                    "side": side,
                    "groups": len(repeated),
                    "group": idx if group else None,
                    "sampled": 9,
                    "usable": verified,
                    "receipt_errors": "|".join(sorted(failures)),
                    "equal_lengths": len(group),
                    "low": group[0] if group else None,
                    "high": group[-1] if group else None,
                    "repair_mm": None,
                    "edit_mm": None,
                    "topology": 0,
                    "target_errors": "",
                    "witness": 0,
                }
                errors = set()
                if group:
                    for stage, name in (
                        (side, "repair_mm"),
                        ("edit_" + side, "edit_mm"),
                    ):
                        ends = [cut(stage, n) for n in (group[0], group[-1])]
                        errors.update(why for _, why in ends if why)
                        if all(not why for _, why in ends):
                            gap = placed_separation(ends[0][0], ends[1][0])
                            if gap is None:
                                row["topology"] = 1
                            else:
                                row[name] = gap
                    row["target_errors"] = "|".join(sorted(errors))
                    row["witness"] = int(
                        row["topology"]
                        or any(
                            row[n] is not None and row[n] > 6
                            for n in ("repair_mm", "edit_mm")
                        )
                    )
                rows.append(row)
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    if (
        digest(plan) != ROSTER
        or scipy.__version__ != "1.14.1"
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Different evaluation roster or native compiler")
    items = read(plan)["roster"]
    if len(items) != 4 or len({i["gid"] for i in items}) != 4:
        raise ValueError("Expected all four independent garments")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "roster": ROSTER,
            "source": SLEEVE_SOURCE,
            "edition": scipy.__version__,
            "points": 9,
            "rule": "All four roster entries; nine equally spaced values across the legal range. Require both measurable sleeve-to-torso joins. Both-gather and plain receipts, all other exported fields fixed; sort only the list of complete oriented stitch entries. Test endpoints of each exact equal-receipt group, in both intended sides for repair and edit. A topology change or greater than 6 mm placed-boundary separation witnesses incompatibility. Retain unusable cases and all denominators.",
        },
    )

    all_rows = []
    for rank, item in enumerate(items, 1):
        dest = a.out / f"rank_{rank}.csv"
        if not dest.exists():
            atomic_table(dest, screen(a.data, rank, item))
        all_rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
