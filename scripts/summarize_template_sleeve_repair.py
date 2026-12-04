"""Summarize paired template repairs by receipt, separating the first four pilot garments."""

import argparse
from pathlib import Path

from summarize_complete_published_frozen import read, write


def summarize(a):
    data = read(a.input)
    d = {
        (int(r["rank"]), r["history"], r["receipt"], r["variant"], r["stage"]): r
        for r in data
    }
    ranks = range(1, 3 if a.pilot else 42)
    groups = (
        {"pilot": range(1, 3)}
        if a.pilot
        else {"all": ranks, "pilot": range(1, 3), "following": range(3, 42)}
    )
    methods = ("redraw", "transport", "transport_exact_source", "transport_exact_both")
    expected = {
        (n, h, v, m, t)
        for n in ranks
        for h in ("gather", "plain")
        for v in ("whole", "relative")
        for m in methods
        for t in ("repair", "edit")
    }
    if set(d) != expected or len(d) != len(data):
        raise ValueError("Incomplete matched trial")
    control = {}
    if bool(a.whole_control) != bool(a.relative_control):
        raise ValueError("Provide both template-free control tables")
    if a.whole_control:
        for receipt, path, label in (
            ("whole", a.whole_control, "whole"),
            ("relative", a.relative_control, "source_model"),
        ):
            rows = [
                r
                for r in read(path)
                if r["variant"] == label and r["stage"] in ("repair", "edit")
            ]
            lookup = {
                (int(r["rank"]), r["history"], r["stage"]): int(r["full"]) for r in rows
            }
            if len(lookup) != len(rows) or set(lookup) != {
                (n, h, t)
                for n in range(1, 42)
                for h in ("gather", "plain")
                for t in ("repair", "edit")
            }:
                raise ValueError("Incomplete frozen template-free control")
            for n in ranks:
                for h in ("gather", "plain"):
                    control[n, h, receipt] = (
                        lookup[n, h, "repair"] * lookup[n, h, "edit"]
                    )
    out = []
    for group, subset in groups.items():
        for v in ("whole", "relative"):
            for hgroup in ("both", "gather", "plain"):
                for m in methods:
                    row = {
                        "sample": group,
                        "receipt": v,
                        "history": hgroup,
                        "method": m,
                        "designs": 0,
                        "both_supported": 0,
                        "repair": 0,
                        "edit": 0,
                        "joint": 0,
                        "gains_vs_redraw": 0,
                        "losses_vs_redraw": 0,
                    }
                    if control:
                        row.update(
                            template_free_joint=0,
                            gains_vs_template_free=0,
                            losses_vs_template_free=0,
                        )
                    for n in subset:
                        for h in ("gather", "plain"):
                            if hgroup not in (h, "both"):
                                continue
                            r, e = (d[n, h, v, m, t] for t in ("repair", "edit"))
                            full = int(r["full"]) * int(e["full"])
                            base = int(d[n, h, v, "redraw", "repair"]["full"]) * int(
                                d[n, h, v, "redraw", "edit"]["full"]
                            )
                            if control:
                                simple = control[n, h, v]
                                row["template_free_joint"] += simple
                                row["gains_vs_template_free"] += int(full > simple)
                                row["losses_vs_template_free"] += int(full < simple)
                            row["designs"] += 1
                            row["both_supported"] += int(
                                r["status"] == e["status"] == "scored"
                            )
                            row["repair"] += int(r["full"])
                            row["edit"] += int(e["full"])
                            row["joint"] += full
                            row["gains_vs_redraw"] += int(full > base)
                            row["losses_vs_redraw"] += int(full < base)
                    out.append(row)
    write(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--whole-control", type=Path)
    p.add_argument("--relative-control", type=Path)
    summarize(p.parse_args())
