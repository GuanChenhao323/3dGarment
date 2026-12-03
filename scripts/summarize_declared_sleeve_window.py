"""Score a complete declared-window crossover at handoff and garment levels."""

import argparse
import csv
from collections import defaultdict
from math import comb
from pathlib import Path

METHODS = ("received_only", "paper_class", "old_code", "declared", "fine", "guarded")
HISTORIES = ("plain", "gather")


def summarize(path, expected_designs):
    with path.open(newline="") as f:
        data = list(csv.DictReader(f))
    by_method = defaultdict(dict)
    for row in data:
        k = (int(row["rank"]), row["history"], row["receipt"])
        group = by_method[row["method"]]
        if k in group:
            raise ValueError("Duplicate handoff")
        group[k] = row
    if set(by_method) != set(METHODS):
        raise ValueError("Different policies")
    ranks = {k[0] for k in by_method["declared"]}
    expected = {(n, h, v) for n in ranks for h in HISTORIES for v in HISTORIES}
    if ranks != set(range(1, expected_designs + 1)) or any(
        set(g) != expected for g in by_method.values()
    ):
        raise ValueError("Incomplete crossover")
    for method in METHODS:
        g = by_method[method]
        supported = [r for r in g.values() if int(r["supported"])]
        design_pass = {
            n
            for n in ranks
            if all(int(g[n, h, v]["joint"]) for h in HISTORIES for v in HISTORIES)
        }
        old = by_method["old_code"]
        old_pass = {
            n
            for n in ranks
            if all(int(old[n, h, v]["joint"]) for h in HISTORIES for v in HISTORIES)
        }
        for n in ranks:
            for h in HISTORIES:
                if (
                    g[n, h, "plain"]["asked_at_source"]
                    != g[n, h, "gather"]["asked_at_source"]
                ):
                    raise ValueError("Source query changed with later receipt")
        gains = len(design_pass - old_pass)
        losses = len(old_pass - design_pass)
        discordant = gains + losses
        exact_p = min(
            1.0,
            2
            * sum(comb(discordant, i) for i in range(min(gains, losses) + 1))
            / 2**discordant,
        )
        yield {
            "method": method,
            "designs": len(ranks),
            "handoffs": len(g),
            "supported": len(supported),
            "false_gather_on_supported": sum(
                r["history"] == "plain" and r["selected"] == "1" for r in supported
            ),
            "missed_gather_on_supported": sum(
                r["history"] == "gather" and r["selected"] == "0" for r in supported
            ),
            "correct_class": sum(int(r["correct_class"]) for r in g.values()),
            "author_queries_per_two_sources_total": sum(
                int(g[n, h, h]["asked_at_source"]) for n in ranks for h in HISTORIES
            ),
            "intact_unchanged": sum(
                int(g[n, h, h]["kept"] or 0) for n in ranks for h in HISTORIES
            ),
            "joint_handoffs": sum(int(r["joint"]) for r in g.values()),
            "all_four_designs": len(design_pass),
            "gained_over_old": gains,
            "lost_from_old": losses,
            "paired_exact_two_sided_p": exact_p,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--expected-designs", type=int, required=True)
    a = p.parse_args()
    rows = list(summarize(a.scores, a.expected_designs))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
