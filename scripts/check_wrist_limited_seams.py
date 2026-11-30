"""Measure false cuff faults before and after accounting for an avatar wrist floor."""

import argparse
import csv
import json
from itertools import islice
from pathlib import Path

import yaml
from assets.bodies.body_params import BodyParameters
from edit_repaired_cuff_fullness import apply_width, circumference, joints, redraft
from test_cuff_wrist_memory import roster


def evaluate(folder, sid):
    design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
    if design["left"]["enable_asym"]["v"]:
        raise ValueError("Asymmetric program")
    nominal = design["sleeve"]["cuff"]["top_ruffle"]["v"]
    wrist = 10 * body["wrist"]
    original = redraft(sid, body, design, 1.0)
    rows = []
    for hand in ("left", "right"):
        upper, lower = joints(original, hand)
        expected = circumference(original, upper, 1)
        opening = circumference(original, upper, 0)
        floor_active = int(opening / nominal < wrist)
        formula_error = abs(max(wrist, opening / nominal) - expected)
        for delta in (0.0, -12.0, 12.0):
            received = (
                apply_width(original, upper, lower, expected + delta)
                if delta
                else original
            )
            length = circumference(received, upper, 0)
            width = circumference(received, upper, 1)
            nominal_target = length / nominal
            pair_flag = any(
                abs(received.edge(s).length() / nominal - received.edge(b).length()) > 3
                for s, b in upper
            )
            for rule, target, flag in (
                ("unchanged", width, False),
                ("equal", length, abs(width - length) > 6),
                ("pair_nominal", nominal_target, pair_flag),
                ("ring_nominal", nominal_target, abs(width - nominal_target) > 6),
                ("wrist_only", wrist, abs(width - wrist) > 6),
                (
                    "ring_with_wrist",
                    max(wrist, nominal_target),
                    abs(width - max(wrist, nominal_target)) > 6,
                ),
            ):
                cut = apply_width(received, upper, lower, target) if flag else received
                error = abs(circumference(cut, upper, 1) - expected)
                rows.append(
                    {
                        "side": hand,
                        "delta_mm": delta,
                        "rule": rule,
                        "at_floor": floor_active,
                        "formula_error_mm": formula_error,
                        "flagged": int(flag),
                        "within_6mm": int(error <= 6),
                        "final_error_mm": error,
                    }
                )
    return rows


def original_roster(root):
    meta = json.loads((root / "clean/batch_protocol.json").read_text())
    from test_frozen_seam_memory import sha

    records = Path(meta["records"])
    if sha(records) != meta["records_sha256"]:
        raise ValueError("Different clean cohort")
    with records.open() as f:
        for rank, (rid, row) in enumerate(
            zip(meta["ids"], map(json.loads, islice(f, len(meta["ids"]))), strict=True),
            1,
        ):
            if rid != row["id"]:
                raise ValueError("Unmatched clean record")
            names = {p["name"] for p in json.loads(row["geometry_text"])["panels"]}
            if all(
                f"sl_{s}_cuff_{v}" in names and f"{s}_sleeve_{v}" in names
                for s in ("left", "right")
                for v in ("f", "b")
            ):
                yield rank, rid.split(":")[0].split("__")


def run(a):
    a.out.mkdir(parents=True, exist_ok=False)
    with (
        (a.out / "conditions.csv").open("x", newline="") as f,
        (a.out / "roster.csv").open("x", newline="") as ledger,
    ):
        w = csv.DictWriter(
            f,
            [
                "cohort",
                "position",
                "side",
                "delta_mm",
                "rule",
                "at_floor",
                "formula_error_mm",
                "flagged",
                "within_6mm",
                "final_error_mm",
            ],
        )
        rosterlog = csv.writer(ledger)
        w.writeheader()
        rosterlog.writerow(["cohort", "position", "included", "reason"])
        for cohort in ("replication", "fresh", "original"):
            cases = (
                original_roster(a.root)
                if cohort == "original"
                else roster(a.root, cohort, a.assembly, a.fresh)
            )
            for rank, parts in cases:
                try:
                    rows = evaluate(a.data.joinpath(*parts), parts[-1])
                except ValueError as exc:
                    rosterlog.writerow([cohort, rank, 0, str(exc)])
                else:
                    rosterlog.writerow([cohort, rank, 1, ""])
                    w.writerows({"cohort": cohort, "position": rank, **r} for r in rows)
                f.flush()
                ledger.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "assembly", "fresh", "data", "out"):
        p.add_argument(field, type=Path)
    run(p.parse_args())
