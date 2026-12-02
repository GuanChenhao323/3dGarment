"""Record native assembly diagnostics for each paired marked-tape observation."""

import argparse
import csv
from pathlib import Path

from edit_matched_cap_intents import read


def stats(parent, i):
    data = read(parent / str(i) / "result.json")["drape"]
    return (
        int(data["static"]),
        int(data["body_collisions"]),
        int(data["self_collisions"]),
    )


def run(root):
    used = set()
    for cohort, folder in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
        ("remaining", "midpoint_replication/fields"),
    ):
        ids = (
            read(root / folder / "protocol.json")["cases"]
            if cohort != "remaining"
            else sorted(set(read(root / "images/summary.json")) - used)
        )
        used.update(ids)
        for rank, gid in enumerate(ids, 1):
            sid = gid.split("__")[-1]
            ref = [
                stats(root / "candidates" / sid / action, i)
                for action in ("repair", "keep")
                for i in range(2)
            ]
            for ratio in (
                (1.0, 1.2) if cohort == "remaining" else (1.0, 1.05, 1.1, 1.15, 1.2)
            ):
                parent = (
                    root / "references" / sid / ("plain" if ratio == 1.0 else "gather")
                    if ratio in (1.0, 1.2)
                    else root / folder / "targets" / sid / f"{ratio:.2f}"
                )
                for i in range(2):
                    static, body, self_collisions = stats(parent, i)
                    yield {
                        "cohort": cohort,
                        "design": rank,
                        "ratio": ratio,
                        "repeat": i,
                        "static": static,
                        "body_contacts": body,
                        "self_contacts": self_collisions,
                        "valid_target": int(
                            (static, body, self_collisions) == (1, 0, 0)
                        ),
                        "valid_references": int(all(r == (1, 0, 0) for r in ref)),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = list(run(a.root))
    if len(rows) != 96:
        raise ValueError("Changed registered physics roster")
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
