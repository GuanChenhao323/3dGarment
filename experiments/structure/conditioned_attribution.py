"""Trace new self-compliance to independent endpoints without changing any grades."""

import argparse
from pathlib import Path

from check_plan_evidence import render

from experiments.structure import grade_count_conditioned as study

RECEIPT = "8f09896981d111a1c258445c2cf9f233900ebf9f62ea88224c2f2b3b594a5d00"
REPORT = Path("reports/conditioned_count_attribution.csv")


def tables(rows):
    out = []
    for group in ("all", "unseen", "novel"):
        for same in (0, 1):
            cohort = [
                r
                for r in rows
                if r["unchanged_map"] == same and (group == "all" or r[group])
            ]
            counts = dict.fromkeys(
                (
                    "self_gains",
                    "incomplete",
                    "wrong_program",
                    "not_verified",
                    "joint",
                    "cut_fail",
                    "new_cut",
                    "over_10mm",
                    "over_50mm",
                    "over_100mm",
                    "joint_over_10mm",
                ),
                0,
            )
            for r in cohort:
                a, b = (r["scores"][k]["final"] for k in ("aa", "ha"))
                if (
                    a["self_pass"] < b["self_pass"]
                    or a["full_rule"] > a["complete"]
                    or a["joint"]
                    != int(a["full_rule"] and a["verified"] and a["self_pass"])
                ):
                    raise ValueError("Changed grades")
                if a["self_pass"] == b["self_pass"]:
                    continue
                counts["self_gains"] += 1
                if not a["complete"]:
                    reason = "incomplete"
                elif not a["full_rule"]:
                    reason = "wrong_program"
                elif not a["verified"]:
                    reason = "not_verified"
                else:
                    reason = "joint"
                counts[reason] += 1
                counts["cut_fail"] += a["t1_fail"]
                counts["new_cut"] += int(a["t1_fail"] and not b["t1_fail"])
                for mm in (10, 50, 100):
                    counts[f"over_{mm}mm"] += int(r["peak_um"] > mm * 1000)
                counts["joint_over_10mm"] += int(a["joint"] and r["peak_um"] > 10000)
            out.append({"group": group, "same_map": same, "n": len(cohort), **counts})
    return out


def run(root, published):
    path = root / study.STUDY
    store = study.store.old
    store.private(root)
    index = store.bind(path, RECEIPT)
    rows = [store.checked(path, index, i) for i in range(1, 501)]
    stats = tables(rows)
    if published and render(stats) != REPORT.read_bytes():
        raise ValueError("Changed aggregate")
    print(render(stats).decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
