"""Partition feedback changes, keeping failures and transitions in both directions."""

import argparse
from pathlib import Path

from check_plan_evidence import render

from experiments.structure import grade_draft_feedback as study

REPORT = Path("reports/draft_feedback_trace.csv")


def state(z):
    if not z["valid"]:
        return "invalid"
    if not z["complete"]:
        return "incomplete"
    if not z["full_rule"]:
        return "incorrect"
    if not z["verified"]:
        return "unverified"
    return "joint" if z["self_pass"] else "own"


def tables(rows):
    out = []
    for name in study.draw.READERS:
        for match in (0, 1):
            for event in ("gain", "loss", "both", "neither"):
                cases = [
                    r["trials"][name]
                    for r in rows
                    if r["trials"][name]["unchanged_map"] == match
                ]
                stats = dict.fromkeys(
                    (
                        "invalid",
                        "incomplete",
                        "incorrect",
                        "unverified",
                        "own",
                        "joint",
                        "cut",
                        "new_cut",
                        "repaired_cut",
                        "over10",
                        "over50",
                        "over100",
                        "joint_gain",
                        "joint_loss",
                        "verified_gain",
                        "verified_loss",
                        "joint_gain_preserved",
                        "t2_gain",
                        "t2_loss",
                    ),
                    0,
                )
                for r in cases:
                    a, b = (r["scores"][arm]["final"] for arm in ("aa", "ha"))
                    if any((state(z) == "joint") != bool(z["joint"]) for z in (a, b)):
                        raise ValueError("Invalid joint state")
                    if ("neither", "loss", "gain", "both")[
                        a["self_pass"] * 2 + b["self_pass"]
                    ] != event:
                        continue
                    stats[state(a)] += 1
                    stats["cut"] += a["t1_fail"]
                    stats["new_cut"] += a["t1_fail"] * (1 - b["t1_fail"])
                    stats["repaired_cut"] += b["t1_fail"] * (1 - a["t1_fail"])
                    for threshold in (10, 50, 100):
                        stats["over" + str(threshold)] += int(
                            r["peak_um"] > 1000 * threshold
                        )
                    for k in ("joint", "verified", "t2"):
                        stats[k + "_gain"] += int(a[k] > b[k])
                        stats[k + "_loss"] += int(a[k] < b[k])
                    stats["joint_gain_preserved"] += int(
                        a["joint"] > b["joint"]
                        and all(a[k] >= b[k] for k in ("iou_ppm", "f1_ppm"))
                    )
                out.append(
                    {"reader": name, "same_map": match, "self_event": event, **stats}
                )
    return out


def run(root, receipt, full, published):
    store = study.store.old
    store.private(root)
    path = root / study.STUDY
    index = store.bind(path, receipt)
    rows = [store.checked(path, index, i) for i in range(1, 501 if full else 9)]
    data = render(tables(rows))
    if full and published and data != REPORT.read_bytes():
        raise ValueError("Table drift")
    print(data.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
