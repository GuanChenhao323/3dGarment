"""Count case-matched joint outcomes and source replies across legal native length histories."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

METHODS = (
    "source_cut",
    "midpoint",
    "always_floor",
    "floor_bit",
    "residue3",
    "fixed_short3",
    "interactive3",
    "rounded_mm",
)
ANCHORS = ("cap", "wrist")
HISTORIES = ("shorter", "longer")


def load_table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def analyze(registry, actions, cohort):
    screen = load_table(registry)
    ids = {int(r["rank"]) for r in screen if r["operation"] == "repair"}
    keys = {(n, h) for n in ids for h in ("repair", "length_edit")}
    if (
        len(screen) != len(keys)
        or {(int(r["rank"]), r["operation"]) for r in screen} != keys
    ):
        raise ValueError("Incomplete collision screen")
    for n in ids:
        if len({r["legal"] for r in screen if int(r["rank"]) == n}) != 1:
            raise ValueError("Inconsistent enrollment")
    legal = {int(r["rank"]) for r in screen if r["legal"] == "1"}
    rows = load_table(actions)
    lookup = {(int(r["rank"]), r["history"], r["method"], r["anchor"]): r for r in rows}
    if len(rows) != len(lookup) or set(lookup) != {
        (n, h, m, a) for n in legal for h in HISTORIES for m in METHODS for a in ANCHORS
    }:
        raise ValueError("Missing legal source or policy")
    for (n, h, m, a), r in lookup.items():
        for k in ("bits", "queries", "sent", "decoded", "repair", "repair_upper_mm"):
            if lookup[n, h, m, "cap"][k] != lookup[n, h, m, "wrist"][k]:
                raise ValueError("Different packet or repair for the two anchors")
        if int(r["joint"]) != int(r["repair"]) * int(r["edit"]):
            raise ValueError("Mismatch in execution")
        baseline = lookup[n, h, "midpoint", a]
        fallback = m not in ("source_cut", "midpoint") and r["decoded"] == "0"
        if fallback and any(
            r[k] != baseline[k]
            for k in ("repair", "edit", "joint", "repair_upper_mm", "edit_upper_mm")
        ):
            raise ValueError("Unanswered query changed receiver")
    out = []
    for anchor in ANCHORS:
        for name in METHODS:
            gains = losses = both = any_pass = 0
            repair = edit = joint = 0
            queried = responses = bits = decoded = upper = 0
            for n in sorted(legal):
                results = []
                for h in HISTORIES:
                    r = lookup[n, h, name, anchor]
                    mid = lookup[n, h, "midpoint", anchor]
                    val = int(r["joint"])
                    results.append(val)
                    gains += val > int(mid["joint"])
                    losses += val < int(mid["joint"])
                    both_ends = r["interval_lo_mm"] and r["interval_hi_mm"]
                    upper += bool(
                        both_ends
                        and float(r["interval_hi_mm"]) - float(r["interval_lo_mm"]) > 6
                    )
                    queried += int(r["queries"]) > 0
                    responses += int(r["bits"]) > 0
                    bits += int(r["bits"])
                    decoded += int(r["decoded"])
                    repair += int(r["repair"])
                    edit += int(r["edit"])
                    joint += val
                both += all(results)
                any_pass += any(results)
            out.append(
                {
                    "cohort": cohort,
                    "anchor": anchor,
                    "method": name,
                    "registered_designs": len(ids),
                    "legal_designs": len(legal),
                    "histories": 2 * len(legal),
                    "interval_over_6mm": upper,
                    "answered_histories": responses,
                    "interactive_histories": queried,
                    "reply_bits": bits,
                    "applied_bounds": decoded,
                    "repair": repair,
                    "edit": edit,
                    "joint": joint,
                    "both_histories_joint": both,
                    "either_history_joint": any_pass,
                    "gained_vs_midpoint": gains,
                    "lost_vs_midpoint": losses,
                }
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort")
    for key in ("registry", "actions", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    rows = analyze(a.registry, a.actions, a.cohort)
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        path = Path(tmp) / "counts.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        path.replace(a.output)
