"""Verify common plain-sleeve controls and report pass rates, costs and paired changes."""

import argparse
from pathlib import Path

from summarize_complete_published_frozen import read, write


def main(a):
    rows = []
    for name, path, n, old in (
        ("original", a.original, 41, a.controls / "sleeve_shape_marks_original.csv"),
        ("external", a.external, 12, a.controls / "sleeve_shape_marks_external.csv"),
        (
            "replication",
            a.replication,
            12,
            a.controls / "sleeve_shape_marks_replication.csv",
        ),
        ("prospective", a.prospective, 12, None),
    ):
        data = read(path)
        d = {(int(r["rank"]), r["condition"], r["method"]): r for r in data}
        methods = (
            "keep",
            "curve",
            "reach_wrist_fixed",
            "reach_wrist_moves",
            "source_choice",
            "receiver_choice",
            "both",
        )
        conds = ("intact", "substituted")
        expected = {(i, c, m) for i in range(1, n + 1) for c in conds for m in methods}
        if len(data) != len(d) or set(d) != expected:
            raise ValueError("Incomplete paired roster")
        if old:
            base = read(old)
            for r in base:
                m = {"keep": "keep", "mark_length": "curve"}.get(r["method"])
                if m is None:
                    continue
                x = d[int(r["rank"]), r["condition"], m]
                if (x["status"], x["full"]) != (r["status"], r["full"]):
                    raise ValueError("Earlier common outcome differs")
        for c in conds:
            for m in methods:
                block = [d[i, c, m] for i in range(1, n + 1)]
                delta = [
                    int(r["full"]) - int(d[int(r["rank"]), c, "keep"]["full"])
                    for r in block
                ]
                rows.append(
                    {
                        "cohort": name,
                        "condition": c,
                        "method": m,
                        "designs": n,
                        "scoreable": sum(r["status"] == "scored" for r in block),
                        "passes": sum(int(r["full"]) for r in block),
                        "gains": sum(v > 0 for v in delta),
                        "losses": sum(v < 0 for v in delta),
                        "applied": sum(int(r["applied"]) for r in block),
                        "total_source_bits": sum(int(r["source_bits"]) for r in block),
                        "total_request_bits": sum(
                            int(r["request_bits"]) for r in block
                        ),
                    }
                )
    write(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("original", "external", "replication", "prospective", "controls", "out"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
