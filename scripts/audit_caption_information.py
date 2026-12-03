"""Count class collisions in source descriptors without exporting text or pattern geometry."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from allocate_sleeve_question_bits import write


def audit(path):
    cases = [
        r
        for r in json.loads(path.read_text())["rows"]
        if r["group"] == "test" and r["reason"] == "unique"
    ]
    groups = defaultdict(lambda: defaultdict(list))
    for r in cases:
        words = tuple(
            sorted(" ".join(k.lower().split()) for k in r["keywords"].split(". "))
        )
        sleeve = tuple(k for k in words if "sleeve" in k or "armhole" in k)
        for key, value in (
            ("all_keywords", words),
            ("sleeve_keywords", sleeve),
            ("whole_text", " ".join(r["description"].lower().split())),
        ):
            groups[key][value].append(r)
    summary = []
    conflicts = []
    for kind, mapping in groups.items():
        mixed = errors = 0
        for n, members in enumerate(mapping.values(), 1):
            counts = Counter(r["history"] for r in members)
            if len(counts) > 1:
                mixed += 1
                errors += min(counts.values())
                conflicts.extend(
                    {
                        "field": kind,
                        "group": n,
                        "rank": r["rank"],
                        "history": r["history"],
                    }
                    for r in members
                )
        summary.append(
            {
                "field": kind,
                "designs": len(cases),
                "distinct_groups": len(mapping),
                "mixed_groups": mixed,
                "minimum_class_errors": errors,
            }
        )
    return summary, conflicts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    summary, conflicts = audit(a.out / "source_private.json")
    write(a.out / "descriptor_support.csv", summary)
    if conflicts:
        write(a.out / "ambiguous_groups.csv", conflicts)
