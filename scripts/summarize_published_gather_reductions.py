"""Report source-branch decisions on all natural garments and CAD grades on selected cases."""

import argparse
import csv
from collections import Counter
from pathlib import Path


METHODS = ("endpoint", "center", "split", "queried", "exact")
REQUESTS = (0.025, 0.05, 0.1)


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def summarize(folder, include_cad):
    screens = []
    replays = []
    for cohort in ("fourth", "fifth", "sixth"):
        old = {
            (int(r["rank"]), r["arm"]): r
            for r in rows(folder / f"prefix_transfer_{cohort}.csv")
        }
        expected = {(i, d) for i, arm in old if arm == "plain" for d in REQUESTS}
        screen = rows(folder / f"natural_reduction_screen_{cohort}.csv")
        obs = {(int(r["rank"]), float(r["decrement"])): r for r in screen}
        if len(obs) != len(screen) or set(obs) != expected:
            raise ValueError("Wrong natural reduction roster")
        controls = set()
        for (i, d), r in sorted(obs.items()):
            orig = old[i, "plain"]
            if (orig["mask"], orig["new_byte"]) != (r["mask"], r["endpoint_byte"]):
                raise ValueError("Source byte or side differs from the frozen roster")
            if not all(r[k] in ("0", "1") for k in (*METHODS, "query")):
                raise ValueError("Invalid survival response")
            if r["queried"] != r["exact"] or (
                r["query"] == "0" and r["queried"] != r["center"]
            ):
                raise ValueError("Unexplained query or decision error")
            disagreement = len({r[m] for m in ("endpoint", "center", "split")}) > 1
            event = r["query"] == "1" or disagreement
            label = "event" if event else "skip"
            if not event and d not in controls:
                label = "control"
                controls.add(d)
            if label != r["selection"]:
                raise ValueError("Incorrect selection")
        screens.extend(screen)
        if include_cad:
            report = rows(folder / f"natural_reduction_replay_{cohort}.csv")
            needed = {
                (i, d, m)
                for (i, d), r in obs.items()
                if r["selection"] != "skip"
                for m in METHODS
            }
            actual = {
                (int(r["rank"]), float(r["decrement"]), r["method"]) for r in report
            }
            if actual != needed or len(actual) != len(report):
                raise ValueError("Incomplete CAD replay")
            for r in report:
                s = obs[int(r["rank"]), float(r["decrement"])]
                m = r["method"]
                if (s["exact"], s[m], s["selection"]) != (
                    r["true_survival"],
                    r["pred_survival"],
                    r["selection"],
                ) or int(r["reply_bits"]) != (m == "queried") * int(s["query"]):
                    raise ValueError("Screen and executed replay disagree")
                if not all(
                    r[k + "_pass"] in ("0", "1")
                    for k in ("repair", "reduce", "increase")
                ):
                    raise ValueError("Invalid CAD grade")
            replays.extend(report)
    for d in REQUESTS:
        g = [r for r in screens if float(r["decrement"]) == d]
        print(
            "reduction",
            d,
            "garments",
            len(g),
            "queries",
            sum(int(r["query"]) for r in g),
            "missed / false gathers",
            {
                m: (
                    sum(r[m] == "0" and r["exact"] == "1" for r in g),
                    sum(r[m] == "1" and r["exact"] == "0" for r in g),
                )
                for m in METHODS[:-1]
            },
        )
    print("selected operations", dict(Counter(r["selection"] for r in screens)))
    if include_cad:
        for m in METHODS:
            group = [r for r in replays if r["method"] == m]
            print(
                m,
                "all stages",
                sum(
                    all(r[k + "_pass"] == "1" for k in ("repair", "reduce", "increase"))
                    for r in group
                ),
                "of",
                len(group),
                "final failures",
                [
                    (r["rank"], r["decrement"], r["increase_mm"])
                    for r in group
                    if r["increase_pass"] == "0"
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("--cad", action="store_true")
    a = p.parse_args()
    summarize(a.reports, a.cad)
