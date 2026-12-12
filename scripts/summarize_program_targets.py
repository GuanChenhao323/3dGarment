"""Check and summarize the published validation calibration without access to any patterns."""

import csv
from collections import Counter
from pathlib import Path


def table(path):
    with path.open(encoding="utf8") as f:
        return [
            {k: v if k in ("source", "kind") else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def report(folder):
    before, source, groups = [
        table(folder / f"program_target_{s}.csv")
        for s in ("calibration_500", "sources_500", "sources_by_kind")
    ]
    for rows in (before, source):
        if [x["rank"] for x in rows] != list(range(1, 501)):
            raise ValueError("Dropped or reordered validation design")
    counts = Counter()
    for a, b in zip(before, source, strict=True):
        if not (
            a["missing"] == a["changed"] == 0
            and a["matched"] == b["n"]
            and a["over"] == b["decoded"]
            and a["stored"] + a["introduced"] - a["cleared"] == a["over"]
            and a["failed"] == b["failed"]
            and a["blocked"] == b["blocked"]
        ):
            raise ValueError("Calibration mismatch")
        for tag in ("", "flagged_"):
            if not (
                b[tag + "native"] + b[tag + "introduced"] - b[tag + "removed"]
                == b[tag + "decoded"]
                and 0
                <= b[tag + "blocked"]
                <= b[tag + "failed"]
                <= b[tag + "decoded"]
                <= b[tag + "n"]
            ):
                raise ValueError("Inconsistent source counts")
        counts["t2"] += a["t2"]
        counts["solved_t2"] += a["repaired_t2"]
        counts["lost_t2"] += a["t2"] > a["repaired_t2"]
        counts["raw_both"] += bool(a["t2"] and not a["over"])
        counts["solved_both"] += bool(a["repaired_t2"] and not a["failed"])
        group = "flagged" if b["flagged_n"] else "unflagged"
        for k in ("t2", "repaired_t2"):
            counts[group + "_" + k] += a[k]
        for k in ("decoded", "failed"):
            counts[group + "_" + k + "_pass"] += b[k] == 0
        counts["flagged_designs"] += b["flagged_n"] > 0
        for k in ("decoded", "failed", "blocked"):
            counts[k + "_designs"] += b[k] > 0
            counts[k + "_outside_flags"] += b[k] > b["flagged_" + k]
        counts["any_without_flags"] += b["n"] > b["flagged_n"]
    totals = {}
    for k in (
        "n",
        "native",
        "ratio_only",
        "decoded",
        "introduced",
        "removed",
        "failed",
        "blocked",
    ):
        total = sum(b[k] for b in source)
        flagged = sum(b["flagged_" + k] for b in source)
        if total != sum(g[k] for g in groups) or flagged != sum(
            g[k]
            for g in groups
            if g["source"] in ("uncertain_drift", "uncertain_other", "unexplained")
        ):
            raise ValueError("Grouped counts do not reconcile")
        totals[k] = {"all": total, "flagged": flagged, "remaining": total - flagged}
    return {"designs": dict(counts), "seams": totals}


if __name__ == "__main__":
    print(report(Path(__file__).resolve().parents[1] / "reports"))
