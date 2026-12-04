"""Pair each pre-damage and receipt-time decision with its executed repair and later edit."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from summarize_complete_published_frozen import index, read

POLICIES = {
    "model": ("model_upper", "archive_model"),
    "ruler": ("received_ruler", "archive_ruler"),
}


def label(row):
    choice = row["selected"]
    if choice not in ("", "0", "1"):
        raise ValueError("Unknown decision")
    correct = choice == ("1" if row["history"] == "gather" else "0")
    if int(row["correct"]) != correct or int(row["joint"]) != int(row["repair"]) * int(
        row["edit"]
    ):
        raise ValueError("Inconsistent recorded label or execution")
    return (
        "correct"
        if correct
        else "undecided"
        if choice == ""
        else "gather_called_plain"
        if row["history"] == "gather"
        else "plain_called_gather"
    )


def save(path, rows):
    with TemporaryDirectory(dir=path.parent) as tmp:
        q = Path(tmp) / "table.csv"
        with q.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        q.replace(path)


def analyze(a):
    all_rows = index(read(a.strict) + read(a.ease) + read(a.archive))
    cases = {(n, h) for n, h, _, _ in all_rows}
    ranks = {
        h: {n for n, history in cases if history == h} for h in ("gather", "plain")
    }
    if any(nums != set(range(1, len(nums) + 1)) for nums in ranks.values()):
        raise ValueError("Nonconsecutive registered source ranks")
    balanced = min(len(x) for x in ranks.values())
    trace = []
    for n, h in sorted(cases):
        for cond in ("intact", "substituted"):
            for name, (b, m) in POLICIES.items():
                rec = all_rows[n, h, cond, b]
                src = all_rows[n, h, cond, m]
                x = label(rec)
                y = label(src)
                r = {
                    "rank": n,
                    "history": h,
                    "subset_first_balanced": int(n <= balanced),
                    "condition": cond,
                    "policy": name,
                    "training_overlap": int(rec["training_design_overlap"]),
                    "receipt_class": x,
                    "source_class": y,
                }
                reference = all_rows[n, h, cond, "archived_class"]
                source_amount = (
                    all_rows[n, h, cond, "archive_model_class_source_amount"]
                    if name == "model"
                    else src
                )
                if label(source_amount) != y:
                    raise ValueError("Class changed during amount-only comparison")
                if y == "correct" and any(
                    source_amount[k] != reference[k]
                    for k in ("repair", "edit", "joint")
                ):
                    raise ValueError(
                        "Known class and source-measured amount disagree with declared control"
                    )
                r["source_measured_amount_joint"] = int(source_amount["joint"])
                for outcome in ("repair", "edit", "joint"):
                    r["receipt_" + outcome] = int(rec[outcome])
                    r["source_" + outcome] = int(src[outcome])
                if cond == "intact" and (
                    x != y
                    or any(
                        r["source_" + k] != r["receipt_" + k]
                        for k in ("repair", "edit", "joint")
                    )
                ):
                    raise ValueError(
                        "At identical intact input the two implementations disagree"
                    )
                trace.append(r)
    groups = [("all", trace)]
    if len(ranks["gather"]) != len(ranks["plain"]):
        groups.append(
            ("first_balanced", [r for r in trace if r["subset_first_balanced"]])
        )
    out = []
    for subset, items in groups:
        for cond in ("intact", "substituted"):
            for name in POLICIES:
                for h in ("both", "plain", "gather"):
                    group = [
                        r
                        for r in items
                        if r["condition"] == cond
                        and r["policy"] == name
                        and h in ("both", r["history"])
                    ]
                    fixed = [
                        r
                        for r in group
                        if r["receipt_class"] != "correct"
                        and r["source_class"] == "correct"
                    ]

                    def gains(rows, k):
                        return sum(r["source_" + k] > r["receipt_" + k] for r in rows)

                    def losses(rows, k):
                        return sum(r["source_" + k] < r["receipt_" + k] for r in rows)

                    out.append(
                        {
                            "subset": subset,
                            "history": h,
                            "condition": cond,
                            "policy": name,
                            "designs": len(group),
                            "corrected_decisions": len(fixed),
                            "introduced_class_failure": sum(
                                r["receipt_class"] == "correct"
                                and r["source_class"] != "correct"
                                for r in group
                            ),
                            "corrected_then_joint": sum(
                                r["source_joint"] for r in fixed
                            ),
                            "corrected_but_joint_failed": sum(
                                not r["source_joint"] for r in fixed
                            ),
                            "remaining_rescued_by_source_measured_amount": sum(
                                not r["source_joint"]
                                and r["source_measured_amount_joint"]
                                for r in fixed
                            ),
                            "remaining_failed_with_source_measured_amount": sum(
                                not r["source_joint"]
                                and not r["source_measured_amount_joint"]
                                for r in fixed
                            ),
                            "corrected_with_joint_gain": gains(fixed, "joint"),
                            "joint_gains": gains(group, "joint"),
                            "joint_losses": losses(group, "joint"),
                            "joint_gains_without_class_correction": gains(
                                group, "joint"
                            )
                            - gains(fixed, "joint"),
                            "repair_gains": gains(group, "repair"),
                            "repair_losses": losses(group, "repair"),
                            "edit_gains": gains(group, "edit"),
                            "edit_losses": losses(group, "edit"),
                        }
                    )
    save(a.trace, trace)
    save(a.summary, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("strict", "ease", "archive", "trace", "summary"):
        p.add_argument(k, type=Path)
    analyze(p.parse_args())
