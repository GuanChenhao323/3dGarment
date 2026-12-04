"""Compare frozen source-model execution under whole, sleeve-only and relative redrafting."""

import argparse
import csv
from pathlib import Path

from trace_sleeve_decisions_to_edits import save


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def keyed(path):
    rows = read_rows(path)
    result = {(r["history"], int(r["rank"]), r["variant"], r["stage"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Repeated grade")
    return result


def analyze(a):
    trace = [
        r
        for r in read_rows(a.trace)
        if r["policy"] == "model" and r["condition"] == "substituted"
    ]
    whole, relative = keyed(a.whole), keyed(a.relative)
    keys = {(r["history"], int(r["rank"])) for r in trace}
    if len(trace) != len(keys) or any(
        {k[:2] for k in table} != keys for table in (whole, relative)
    ):
        raise ValueError("Unequal garment rosters")
    cases = []
    for r in trace:
        k = r["history"], int(r["rank"])
        out = {
            "history": k[0],
            "rank": k[1],
            "source_class": r["source_class"],
            "receipt_class": r["receipt_class"],
        }
        for name, table, neutral, receipt, method in (
            ("whole", whole, "whole_no_change", "whole", "whole"),
            ("sleeves", whole, "sleeves_no_change", "sleeves", "sleeves"),
            ("relative", relative, "null", "substitution", "source_model"),
        ):
            for field, variant, stage in (
                ("null", neutral, "input"),
                ("input", receipt, "input"),
                ("repair", method, "repair"),
                ("edit", method, "edit"),
            ):
                z = table[(*k, variant, stage)]
                out[name + "_" + field] = int(z["full"])
                if field == "input":
                    out[name + "_available"] = int(z["status"] != "unavailable")
            out[name + "_joint"] = out[name + "_repair"] * out[name + "_edit"]
        for stage in ("repair", "edit", "joint"):
            if out["whole_" + stage] != int(r["source_" + stage]):
                raise ValueError("Independent replay differs from frozen archive")
        out["fixed_class_joint_failure"] = int(
            r["receipt_class"] != "correct"
            and r["source_class"] == "correct"
            and not out["whole_joint"]
        )
        cases.append(out)
    groups = []
    for subset, rows in (
        ("all", cases),
        (
            "corrected_class_joint_failed",
            [r for r in cases if r["fixed_class_joint_failure"]],
        ),
    ):
        for h in ("both", "gather", "plain"):
            sel = [r for r in rows if h == "both" or r["history"] == h]
            for method in ("whole", "sleeves", "relative"):
                groups.append(
                    dict(
                        subset=subset,
                        history=h,
                        variant=method,
                        designs=len(sel),
                        **{
                            x: sum(r[method + "_" + x] for r in sel)
                            for x in (
                                "null",
                                "available",
                                "input",
                                "repair",
                                "edit",
                                "joint",
                            )
                        },
                        joint_gains_vs_whole=sum(
                            r[method + "_joint"] > r["whole_joint"] for r in sel
                        ),
                        joint_losses_vs_whole=sum(
                            r[method + "_joint"] < r["whole_joint"] for r in sel
                        ),
                    )
                )
    save(a.cases, cases)
    save(a.summary, groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("trace", "whole", "relative", "cases", "summary"):
        p.add_argument(k, type=Path)
    analyze(p.parse_args())
