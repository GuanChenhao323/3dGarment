"""Summarize paired external sleeve edits without losing unsupported designs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(path, n_designs):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = sorted({(r["history"], int(r["rank"])) for r in rows})
    policies = sorted({(r["method"], r["edit_policy"]) for r in rows})
    if len(ids) != n_designs or {x[1] for x in policies} != {"uniform", "fraction"}:
        raise ValueError("Wrong roster or length policies")
    data = defaultdict(dict)
    for r in rows:
        key = (r["history"], int(r["rank"]))
        p = (r["method"], r["edit_policy"])
        if key in data[p]:
            raise ValueError("Duplicate case")
        data[p][key] = r
    if any(sorted(g) != ids for g in data.values()):
        raise ValueError("Incomplete policy")
    first = next(iter(data.values()))
    for p, g in data.items():
        for key in ids:
            if any(
                g[key][k] != first[key][k]
                for k in ("source_match", "source_status", "external_split")
            ):
                raise ValueError("Reference changed across policies")
        for group, chosen in (
            ("all", ids),
            ("matched_source", [k for k in ids if first[k]["source_match"] == "1"]),
            ("external_test", [k for k in ids if first[k]["external_split"] == "test"]),
            (
                "external_test_matched",
                [
                    k
                    for k in ids
                    if first[k]["external_split"] == "test"
                    and first[k]["source_match"] == "1"
                ],
            ),
        ):
            for label in ("all", "plain", "gather"):
                sample = [g[k] for k in chosen if label == "all" or k[0] == label]
                if not sample:
                    continue
                out = {
                    "group": group,
                    "history": label,
                    "method": p[0],
                    "policy": p[1],
                    "n": len(sample),
                }
                for col in (
                    "supported",
                    "repair",
                    "edit",
                    "joint",
                    "registered_source_sleeves",
                    "registered_target_sleeves",
                    "registered_joint_sleeves",
                ):
                    if col in rows[0] or any(col in r for r in rows):
                        out[col] = sum(int(r.get(col) or 0) for r in sample)
                diffs = [
                    float(r["target_reach_mm"]) - float(r["old_reach_mm"])
                    for r in sample
                    if r.get("target_reach_mm") and r.get("old_reach_mm")
                ]
                out["measurable_source_and_target"] = len(diffs)
                out["reach_increase_over_3mm"] = sum(x > 3 for x in diffs)
                out["median_reach_change_mm"] = median(diffs) if diffs else None
                yield out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--designs", type=int, required=True)
    a = p.parse_args()
    results = list(summarize(a.scores, a.designs))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
