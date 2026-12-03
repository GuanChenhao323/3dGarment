"""Compare template-assisted and archived edits at the design level."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path


def summarize(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    cases = defaultdict(dict)
    for r in rows:
        k = (r["receipt"], r["history"])
        group = cases[int(r["rank"])]
        if k in group:
            raise ValueError("Duplicate handoff")
        group[k] = r
    wanted = set(product(("plain", "gather"), repeat=2))
    if set(cases) != set(range(1, 42)) or any(
        set(group) != wanted for group in cases.values()
    ):
        raise ValueError("Expected all four handoffs on the 41 registered releases")
    for n, group in sorted(cases.items()):
        source = {r["native_exact_source_pass"] for r in group.values()}
        if len(source) != 1:
            raise ValueError("Inconsistent native reference check")
        out = {
            "rank": n,
            "native_exact_source_pass": int(source.pop()),
            "intact_preserved": sum(
                int(group[h, h]["intact_unchanged"]) for h in ("plain", "gather")
            ),
        }
        for policy, repair, edit, joint in (
            ("paper", "base_repair", "base_edit", "base_joint"),
            ("template_edit", "base_repair", "template_edit", "template_edit_joint"),
            (
                "template_both",
                "template_repair",
                "template_both_edit",
                "template_both_joint",
            ),
        ):
            for r in group.values():
                if int(r[joint]) != int(r[repair]) * int(r[edit]):
                    raise ValueError("Inconsistent task conjunction")
            out[policy + "_repairs"] = sum(int(r[repair]) for r in group.values())
            out[policy + "_edits"] = sum(int(r[edit]) for r in group.values())
            out[policy + "_joint"] = sum(int(r[joint]) for r in group.values())
            out[policy + "_full"] = int(out[policy + "_joint"] == 4)
        yield out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scores", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    results = list(summarize(a.scores))
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
