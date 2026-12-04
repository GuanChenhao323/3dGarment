"""Pair the release-relative substitution with the original whole-garment run for each design."""

import argparse
from pathlib import Path

from summarize_complete_published_frozen import read, write


def main(a):
    raw = read(a.relative)
    d = {(int(r["rank"]), r["history"], r["variant"], r["stage"]): r for r in raw}
    actual = read(a.whole)
    previous = {
        (int(r["rank"]), r["history"], r["stage"]): int(r["full"])
        for r in actual
        if r["variant"] == "whole"
    }
    methods = ("received_ruler", "source_ruler", "source_model")
    expected = {
        (n, h, m, t)
        for n in range(1, 42)
        for h in ("plain", "gather")
        for m in ("null", "substitution", *methods)
        for t in (("input",) if m in ("null", "substitution") else ("repair", "edit"))
    }
    if set(d) != expected or len(d) != len(raw) or len(previous) != 246:
        raise ValueError("Incomplete cohort")
    out = []
    for hgroup in ("both", "plain", "gather"):
        for method in methods:
            row = {
                "history": hgroup,
                "method": method,
                "designs": 0,
                "null_pass": 0,
                "input_pass": 0,
                "class_correct_on_supported": 0,
                "both_supported": 0,
                "repair": 0,
                "edit": 0,
                "joint": 0,
                "gain_vs_received_ruler": 0,
                "loss_vs_received_ruler": 0,
                "gain_vs_whole_archive": 0,
                "loss_vs_whole_archive": 0,
            }
            for n, h, m, t in sorted(expected):
                if m != method or t != "repair" or hgroup not in (h, "both"):
                    continue
                r = d[n, h, m, t]
                e = d[n, h, m, "edit"]
                supported = r["status"] == e["status"] == "scored"
                result = int(r["full"]) * int(e["full"])
                ruler = int(d[n, h, "received_ruler", "repair"]["full"]) * int(
                    d[n, h, "received_ruler", "edit"]["full"]
                )
                whole = previous[n, h, "repair"] * previous[n, h, "edit"]
                row["designs"] += 1
                row["null_pass"] += int(d[n, h, "null", "input"]["full"])
                row["input_pass"] += int(d[n, h, "substitution", "input"]["full"])
                row["both_supported"] += supported
                row["class_correct_on_supported"] += supported and r["selected"] == str(
                    int(h == "gather")
                )
                row["repair"] += int(r["full"])
                row["edit"] += int(e["full"])
                row["joint"] += result
                row["gain_vs_received_ruler"] += result > ruler
                row["loss_vs_received_ruler"] += result < ruler
                row["gain_vs_whole_archive"] += result > whole
                row["loss_vs_whole_archive"] += result < whole
            out.append(row)
    write(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("relative", "whole", "out"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
