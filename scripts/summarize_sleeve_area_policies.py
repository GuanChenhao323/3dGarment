"""Summarize held-out source decisions, returned actions and changes relative to a paired control."""

import argparse
from statistics import median
from pathlib import Path

from summarize_sleeve_material_repair import read, save


def summarize(a):
    source = read(a.scores)
    bank = {(int(r["rank"]), r["method"]): r for r in source}
    if len(source) != len(bank):
        raise ValueError("Duplicate action")
    ranks = sorted({i for i, _ in bank})
    methods = sorted({m for _, m in bank})
    count = 18 if a.study == "mixed" else 9
    if ranks != list(range(1, count + 1)) or len(bank) != count * len(methods):
        raise ValueError("Incomplete study")
    ref = {
        "calibrated": "absolute",
        "network": "segmented_drape",
        "mixed": "drape_continuous",
    }[a.study]
    subsets = {"all": ranks}
    if a.study == "mixed":
        for mask in ("00", "01", "10", "11"):
            subsets[mask] = [i for i in ranks if bank[i, ref]["mask"] == mask]
    else:
        subsets["after_pilot"] = ranks[1:]
    output = []
    for subset, group in subsets.items():
        for method in methods:
            rows = [bank[i, method] for i in group]
            if any(int(r["joint"]) != int(r["repair"]) * int(r["edit"]) for r in rows):
                raise ValueError("Inconsistent action grade")
            diffs = [
                int(bank[i, method]["joint"]) - int(bank[i, ref]["joint"])
                for i in group
            ]
            mm = [float(r["repair_mm"]) for r in rows if r["repair_mm"]]
            entry = {
                "subset": subset,
                "method": method,
                "designs": len(rows),
                "returned": sum(bool(r["selected"]) for r in rows),
                "side_exact": sum(
                    int(r["side_exact" if a.study == "mixed" else "side_correct"])
                    for r in rows
                ),
                "repair": sum(int(r["repair"]) for r in rows),
                "edit": sum(int(r["edit"]) for r in rows),
                "joint": sum(int(r["joint"]) for r in rows),
                "scored_contours": len(mm),
                "median_repair_mm": median(mm) if mm else None,
                "gained_vs_reference": diffs.count(1),
                "lost_vs_reference": diffs.count(-1),
            }
            if a.study == "mixed":
                entry.update(
                    false_gathers=sum(int(r["false_gathers"]) for r in rows),
                    missed_gathers=sum(int(r["missed_gathers"]) for r in rows),
                )
            output.append(entry)
    save(a.summary, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("calibrated", "network", "mixed"))
    p.add_argument("scores", type=Path)
    p.add_argument("summary", type=Path)
    summarize(p.parse_args())
