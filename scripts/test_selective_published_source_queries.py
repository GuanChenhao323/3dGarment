"""Request numeric source fullness only when the declared gather has no received evidence."""

import argparse
import csv
from math import comb
from pathlib import Path

from test_shared_sleeve_reach_families import save


def distribution(delta, budget):
    positive, negative = delta.count(1), delta.count(-1)
    zero = len(delta) - positive - negative
    pmf = {}
    total = comb(len(delta), budget)
    for i in range(min(positive, budget) + 1):
        for j in range(min(negative, budget - i) + 1):
            rest = budget - i - j
            if rest <= zero:
                net = i - j
                pmf[net] = pmf.get(net, 0) + comb(positive, i) * comb(
                    negative, j
                ) * comb(zero, rest)
    if sum(pmf.values()) != total:
        raise ValueError("Incomplete equal-budget random comparator")
    return pmf, total


def run(a):
    with a.scores.open(newline="") as f:
        records = list(csv.DictReader(f))
    table = {
        (int(v["rank"]), v["history"], v["condition"], v["method"]): v for v in records
    }
    if len(table) != len(records):
        raise ValueError("Repeated registered handoff")
    rows = []
    summaries = []
    for start, end in ((1, 8), (9, 41), (1, 41)):
        selected = []
        for n in range(start, end + 1):
            for h in ("plain", "gather"):
                for c in ("intact", "substituted"):
                    key = (n, h, c)
                    bit = table[(*key, "bit_received_ratio")]
                    full = table[(*key, "archived_class")]
                    ruler = table[(*key, "received_ruler")]
                    gather = h == "gather"
                    if (
                        int(bit["selected"]) != gather
                        or int(full["selected"]) != gather
                    ):
                        raise ValueError("Declaration mismatch")
                    ask = gather and ruler["selected"] == "0"
                    chosen = full if ask else bit
                    if not gather and any(
                        full[k] != bit[k]
                        for k in ("repair", "edit", "joint", "supported")
                    ):
                        raise ValueError("Numeric request changes plain receiver")
                    item = {
                        "rank": n,
                        "history": h,
                        "condition": c,
                        "ask": int(ask),
                        "base": int(bit["joint"]),
                        "always": int(full["joint"]),
                        "selected": int(chosen["joint"]),
                        "repair": int(chosen["repair"]),
                        "edit": int(chosen["edit"]),
                        "supported": int(chosen["supported"]),
                    }
                    selected.append(item)
                    if start == 1 and end == 41:
                        rows.append(item)
        nasks = sum(v["ask"] for v in selected)
        gathers = [v for v in selected if v["history"] == "gather"]
        delta = [v["always"] - v["base"] for v in gathers]
        pmf, total = distribution(delta, nasks)
        base = sum(v["base"] for v in selected)
        value = sum(v["selected"] for v in selected)
        summaries.append(
            {
                "first": start,
                "last": end,
                "handoffs": len(selected),
                "asks": nasks,
                "all_gather_requests": len(gathers),
                "base": base,
                "selective": value,
                "always": sum(v["always"] for v in selected),
                "rescued": sum(v["selected"] > v["base"] for v in selected),
                "lost": sum(v["selected"] < v["base"] for v in selected),
                "diff_from_always": sum(v["selected"] != v["always"] for v in selected),
                "random_expected": base + sum(i * j / total for i, j in pmf.items()),
                "random_equal_or_better": sum(
                    j for i, j in pmf.items() if base + i >= value
                )
                / total,
            }
        )
    a.out.mkdir(parents=True, exist_ok=True)
    save(a.out / "handoffs.csv", rows)
    save(a.out / "summary.csv", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    run(p.parse_args())
