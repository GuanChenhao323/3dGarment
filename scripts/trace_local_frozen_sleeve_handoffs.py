"""Compare whole and four-panel substitutions on the same designs and model decisions."""

import argparse
from pathlib import Path

from summarize_complete_published_frozen import read
from trace_sleeve_decisions_to_edits import save


def run(a):
    data = read(a.local)
    loc = {(int(x["rank"]), x["history"], x["variant"], x["stage"]): x for x in data}
    traces = [r for r in read(a.whole_trace) if r["condition"] == "substituted"]
    whole = {(int(r["rank"]), r["history"], r["policy"]): r for r in traces}
    ids = {(n, h) for n, h, _ in whole}
    methods = (
        ("source_model", "source_ruler", "received_ruler")
        if a.historical
        else ("source_model", "source_ruler", "received_model", "received_ruler")
    )
    expected = {
        (*k, m, t)
        for k in ids
        for m in ("substitution", "null", *methods)
        for t in (("input",) if m in ("substitution", "null") else ("repair", "edit"))
    }
    if (
        set(loc) != expected
        or len(data) != len(expected)
        or len(whole) != len(traces)
        or set(whole) != {(*k, m) for k in ids for m in ("model", "ruler")}
    ):
        raise ValueError("Different or incomplete experiment rosters")
    cases = []
    for n, h in sorted(ids):
        inc = loc[n, h, "substitution", "input"]
        available = inc["status"] != "unavailable"
        for m in methods:
            timing, policy = m.split("_")
            column = "source" if timing == "source" else "receipt"
            original = whole[n, h, policy]
            truth = "1" if h == "gather" else "0"
            r, e = (loc[n, h, m, t] for t in ("repair", "edit"))
            flag = r["selected"]
            if (
                flag not in ("0", "1", "")
                or flag != e["selected"]
                or r["bits"] != e["bits"]
            ):
                raise ValueError("Inconsistent local class")
            label = (
                "correct"
                if flag == truth
                else "undecided"
                if flag == ""
                else "gather_called_plain"
                if h == "gather"
                else "plain_called_gather"
            )
            if timing == "source" and original["source_class"] != label:
                raise ValueError("Archived class changed with the damage")
            if not available and (
                int(r["full"]) or int(e["full"]) or (timing == "received" and flag)
            ):
                raise ValueError("Missing receipt generated a measured action")
            rpass, epass = int(r["full"]), int(e["full"])
            cases.append(
                {
                    "rank": n,
                    "history": h,
                    "method": m,
                    "balanced": int(original["subset_first_balanced"]),
                    "training_overlap": int(original["training_overlap"]),
                    "local_available": int(available),
                    "local_input_pass": int(inc["full"]),
                    "local_null_pass": int(loc[n, h, "null", "input"]["full"]),
                    "whole_class": original[column + "_class"],
                    "local_class": label,
                    "whole_repair": int(original[column + "_repair"]),
                    "whole_edit": int(original[column + "_edit"]),
                    "whole_joint": int(original[column + "_joint"]),
                    "local_repair": rpass,
                    "local_edit": epass,
                    "local_joint": rpass * epass,
                }
            )
    save(a.cases, cases)
    groups = {
        "all": cases,
        "available": [x for x in cases if x["local_available"]],
        "outside_tolerance": [
            x for x in cases if x["local_available"] and not x["local_input_pass"]
        ],
    }
    if any(not x["balanced"] for x in cases):
        groups["balanced"] = [x for x in cases if x["balanced"]]
    counts = []
    for subset, block in groups.items():
        for m in methods:
            for h in ("both", "gather", "plain"):
                rs = [
                    r for r in block if r["method"] == m and h in ("both", r["history"])
                ]
                available = [r for r in rs if r["local_available"]]
                counts.append(
                    dict(
                        subset=subset,
                        method=m,
                        history=h,
                        registered=len(rs),
                        local_available=len(available),
                        local_null_pass=sum(r["local_null_pass"] for r in rs),
                        input_within=sum(r["local_input_pass"] for r in rs),
                        **{
                            k: sum(r["local_class"] == k for r in available)
                            for k in (
                                "correct",
                                "undecided",
                                "gather_called_plain",
                                "plain_called_gather",
                            )
                        },
                        whole_correct_on_available=sum(
                            r["whole_class"] == "correct" for r in available
                        ),
                        local_class_fixed=sum(
                            r["whole_class"] != "correct"
                            and r["local_class"] == "correct"
                            for r in available
                        ),
                        local_class_lost=sum(
                            r["whole_class"] == "correct"
                            and r["local_class"] != "correct"
                            for r in available
                        ),
                        **{
                            k: sum(r[k] for r in rs)
                            for k in (
                                "local_repair",
                                "local_edit",
                                "local_joint",
                                "whole_joint",
                            )
                        },
                        paired_joint_gains=sum(
                            r["local_joint"] > r["whole_joint"] for r in rs
                        ),
                        paired_joint_losses=sum(
                            r["local_joint"] < r["whole_joint"] for r in rs
                        ),
                    )
                )
    save(a.summary, counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("local", "whole_trace", "cases", "summary"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--historical",
        action="store_true",
        help="The older cohort queried the local ruler only at receipt time.",
    )
    run(p.parse_args())
