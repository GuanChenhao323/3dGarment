"""Follow the same source decisions through direct drawing and transported template edits."""

import argparse
from pathlib import Path

from summarize_complete_published_frozen import read
from trace_sleeve_decisions_to_edits import save


def trace(args):
    whole = {
        (int(r["rank"]), r["history"], r["policy"]): r
        for r in read(args.trace)
        if r["condition"] == "substituted"
    }
    roster = {(n, h) for n, h, _ in whole}
    methods = (
        "unchanged",
        "redraw",
        "transport",
        "ruler_redraw",
        "ruler_transport",
        "transport_exact_source",
        "transport_exact_both",
    )
    rows = read(args.template)
    grid = {
        (int(r["rank"]), r["history"], r["receipt"], r["variant"], r["stage"]): r
        for r in rows
    }
    if set(whole) != {(*k, p) for k in roster for p in ("model", "ruler")} or any(
        int(r["training_overlap"]) for r in whole.values()
    ):
        raise ValueError("Incomplete or previously trained source roster")
    if len(grid) != len(rows) or set(grid) != {
        (*k, v, m, t)
        for k in roster
        for v in ("whole", "relative")
        for m in methods
        for t in ("repair", "edit")
    }:
        raise ValueError("Incomplete template execution grid")
    cases = []
    for n, h in sorted(roster):
        src = whole[n, h, "model"]
        for receipt in ("whole", "relative"):
            labels = [
                grid[n, h, receipt, "transport", t]["source_q"]
                for t in ("repair", "edit")
            ]
            if len(set(labels)) != 1 or (not labels[0]) != (
                src["source_class"] == "undecided"
            ):
                raise ValueError("Stored class differs from template input")
            case = {
                "rank": n,
                "history": h,
                "receipt": receipt,
                "model_source_class": src["source_class"],
            }
            for method in methods:
                rp, ed = (grid[n, h, receipt, method, t] for t in ("repair", "edit"))
                case[method + "_repair"] = int(rp["full"])
                case[method + "_edit"] = int(ed["full"])
                case[method + "_joint"] = int(rp["full"]) * int(ed["full"])
            if receipt == "whole":
                for p in ("model", "ruler"):
                    case["original_" + p + "_joint"] = int(
                        whole[n, h, p]["source_joint"]
                    )
            cases.append(case)
    # Source trace contains the comparison without an editing template for whole receipts only.
    for case in cases:
        for p in ("model", "ruler"):
            case.setdefault("original_" + p + "_joint", None)
    summary = []
    comparisons = [
        ("unchanged", "redraw"),
        ("redraw", "transport"),
        ("ruler_redraw", "ruler_transport"),
        ("transport", "ruler_transport"),
        ("transport", "transport_exact_source"),
        ("transport_exact_source", "transport_exact_both"),
    ]
    for receipt in ("whole", "relative"):
        pairs = comparisons + (
            [("original_model", "transport"), ("original_ruler", "ruler_transport")]
            if receipt == "whole"
            else []
        )
        for a, b in pairs:
            for subgroup in ("all", "correct_but_failed_original", "gather", "plain"):
                group = [
                    r
                    for r in cases
                    if r["receipt"] == receipt
                    and (
                        subgroup == "all"
                        or r["history"] == subgroup
                        or (
                            subgroup == "correct_but_failed_original"
                            and r["model_source_class"] == "correct"
                            and whole[r["rank"], r["history"], "model"]["source_joint"]
                            == "0"
                        )
                    )
                ]
                outcomes = [(r[a + "_joint"], r[b + "_joint"]) for r in group]
                summary.append(
                    {
                        "receipt": receipt,
                        "subgroup": subgroup,
                        "before": a,
                        "after": b,
                        "designs": len(group),
                        "before_joint": sum(x for x, y in outcomes),
                        "after_joint": sum(y for x, y in outcomes),
                        "gains": sum(y > x for x, y in outcomes),
                        "losses": sum(y < x for x, y in outcomes),
                    }
                )
    save(args.cases, cases)
    save(args.summary, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "template", "cases", "summary"):
        parser.add_argument(name, type=Path)
    trace(parser.parse_args())
