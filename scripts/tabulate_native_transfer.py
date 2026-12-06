"""Render paired garment-level results from the scalar native transfer records."""

import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def matched(rows):
    indexed = {(r["edition"], r["side"], r["stratum"]): r for r in rows}
    keys = {
        (str(e), s, str(i))
        for e in (0, 1)
        for s in ("left", "right")
        for i in range(16)
    }
    if set(indexed) != keys or len(rows) != len(keys):
        raise ValueError("Incomplete or duplicated command keys")
    return indexed


def columns(root, garment):
    old = read(root / f"joint_native_transfer_{garment}.csv")
    cal = read(root / f"joint_native_calibrated_{garment}.csv")
    program = read(root / f"joint_native_program_{garment}.csv")
    paired = matched([r for r in old if r["method"] == "joint6"])
    result = {}
    for label, source, method in (
        ("Uniform six bits", old, "uniform6"),
        ("Transferred, 16:16", old, "shaped6"),
        ("Transferred, 1:31", old, "joint6"),
        ("Target grid, 16:16", cal, "shaped6"),
        ("Target grid, 1:31", cal, "joint6"),
        ("Target program", program, None),
        ("Uniform eight bits", old, "uniform8"),
    ):
        group = matched([r for r in source if method is None or r["method"] == method])
        if any(r["length"] != paired[k]["length"] for k, r in group.items()):
            raise ValueError("Different source sleeve lengths")
        if source is cal:
            baseline = matched([r for r in old if r["method"] == method])
            if any(
                r["transferred_pass"] != baseline[k]["joint"] for k, r in group.items()
            ):
                raise ValueError("Transferred comparison changed")
        field = "calibrated_pass" if source is cal else "joint"
        count = sum(int(r[field]) for r in group.values())
        peak = max(float(r["edit_mm"]) for r in group.values())
        result[label] = f"{count} & {peak:.2f}"
    return result


def run(a):
    first, second = (columns(a.reports, g) for g in ("initial1", "followup2"))
    body = "\n".join(
        f"{label} & {v} & {second[label]} " + r"\\" for label, v in first.items()
    )
    head = "\\begin{tabular}{lrrrr}\\toprule\n&\\multicolumn{2}{c}{Garment 1}&\\multicolumn{2}{c}{Garment 2}\\\\\nRule & $n$ & $e$ & $n$ & $e$\\\\\\midrule\n"
    tail = "\n\\bottomrule\\end{tabular}"
    a.out.write_bytes((head + body + tail + "\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("out", type=Path)
    run(p.parse_args())
