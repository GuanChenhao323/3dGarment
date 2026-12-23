"""Check per-edit reader paths and the coverage of an unobservable choice."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from draw_port_stream import checked
from summarize_visual_mates import write

from experiments.structure.grade_resize_guard import STUDY, orig

SEALED = "e24c33ed82e233aa92353fbcaf0a4ae865c81739c674957cc6701735f8dd1c7b"


def audit(rows):
    counts = Counter()
    for row in rows:
        for e in row["edits"]:
            emitted, lookup, roles, numbers, guard, declared, plain = [
                e[k]["ok"]
                for k in (
                    "emitted",
                    "lookup",
                    "roles",
                    "numbers",
                    "equal",
                    "declared",
                    "plain",
                )
            ]
            counts["interactions"] += emitted - roles != numbers - lookup
            counts["two_changed"] += (roles != lookup) and (numbers != lookup)
            counts["equal_plain_diff"] += guard != plain
            counts["union"] += bool(emitted or guard)
            counts["union_outside_declared"] += bool(
                (emitted or guard) and not declared
            )
            counts["declared_only"] += bool(declared and not (emitted or guard))
            counts["declared_fail_only_cut"] += bool(
                e["declared"]["cut"] and not e["declared"]["own_fail"]
            )
            counts["residual"] += e["declared"]["own_fail"]
            counts["count"] += 1
    return [dict(counts)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    args = p.parse_args()
    folder = args.root / STUDY
    tab = orig.bind(folder, SEALED)
    result = audit(checked(folder, tab, i) for i in range(1, 501))
    if result[0]["count"] != 888:
        raise ValueError("Missing attempts")
    path = Path("reports/resize_guard_overlap.csv")
    if args.published:
        if render(result) != path.read_bytes():
            raise ValueError("Different overlap")
    else:
        write(path, result)
    print(result)
