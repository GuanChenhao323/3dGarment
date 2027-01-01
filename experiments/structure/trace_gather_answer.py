"""Join changes at named edges to independent geometric outcomes on the same designs."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render

from experiments.structure import grade_gather_answer as study
from experiments.structure.trace_draft_feedback import state

REPORT = Path("reports/one_gather_trace.csv")


def summarize(rows):
    groups = {}
    for a, b in rows:
        for reader, trial in a["trials"].items():
            named = [b["scores"][arm]["named"] for arm in ("height", reader)]
            event = ("neither", "gain", "loss", "both")[2 * named[0] + named[1]]
            h = trial["scores"]["hh"]["final"]
            for arm in ("ha", "aa"):
                x = trial["scores"][arm]["final"]
                k = (reader, arm, event)
                z = groups.setdefault(k, Counter())
                if state(x) == "joint" and not x["joint"]:
                    raise ValueError("Invalid Joint")
                z["n"] += 1
                z["answered"] += b["answered"]
                z[state(x)] += 1
                z["old_joint"] += h["joint"]
                z["gain"] += x["joint"] > h["joint"]
                z["loss"] += x["joint"] < h["joint"]
                z["stable_gain"] += x["joint"] > h["joint"] and (
                    arm == "ha" or trial["unchanged_map"]
                )
                z["preserved_gain"] += x["joint"] > h["joint"] and all(
                    x[m] >= h[m] for m in ("iou_ppm", "f1_ppm")
                )
                z["old_cut"] += h["t1_fail"]
                z["new_cut"] += x["t1_fail"] > h["t1_fail"]
                z["over10"] += arm == "aa" and trial["peak_um"] > 10000
    fields = (
        "n",
        "answered",
        "old_joint",
        "invalid",
        "incomplete",
        "incorrect",
        "unverified",
        "own",
        "joint",
        "gain",
        "loss",
        "stable_gain",
        "preserved_gain",
        "old_cut",
        "new_cut",
        "over10",
    )
    return [
        {"reader": k, "arm": arm, "named_change": e, **{f: z[f] for f in fields}}
        for (k, arm, e), z in sorted(groups.items())
    ]


def run(root, receipt, full, published):
    arc = study.store.old
    arc.private(root)
    key = study.draw.responses.STUDY
    a = root / study.STUDY
    b = root / key
    ia = arc.bind(a, receipt)
    ib = arc.bind(b, study.draw.ARCHIVES[key])
    rows = []
    for i in range(1, 501 if full else 9):
        r, s = arc.checked(a, ia, i), arc.checked(b, ib, i)
        if r["input"][key] != ib[f"case_{i:03d}.json"] or r["rank"] != s["rank"]:
            raise ValueError("Different input")
        rows.append((r, s))
    data = render(summarize(rows))
    if full and published and data != REPORT.read_bytes():
        raise ValueError("Trace drift")
    print(data.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
