"""Choose which question each sender receives under a batch communication budget."""

import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


def readrows(file):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(file, rows):
    with file.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fit(training, partial=None):
    cases = defaultdict(dict)
    for r in readrows(training):
        cases[r["rank"], r["history"], r["condition"]][r["method"]] = r
    if len(cases) != 164:
        raise ValueError("Unexpected training cohort")
    counts = Counter()
    gains = Counter()
    for scores in cases.values():
        ruler = scores["received_ruler"]
        group = int(ruler["selected"])
        counts[group] += 1
        for q, method in (
            ("class", "bit_received_ratio"),
            ("amount", "archived_class"),
        ):
            gains[group, q] += int(scores[method]["joint"]) - int(ruler["joint"])
    if partial is not None:
        alternate = defaultdict(dict)
        for row in readrows(partial):
            if row["condition"] in ("half_excess", "half_headroom"):
                alternate[row["rank"], row["condition"]][row["method"]] = row
        if len(alternate) != 82:
            raise ValueError("Expected the registered partial damage training table")
        for scores in alternate.values():
            ruler = scores["received_ruler"]
            group = int(ruler["receipt_class"])
            counts[group] += 1
            for q, method in (("class", "one_bit"), ("amount", "full_amount")):
                gains[group, q] += int(scores[method]["joint"]) - int(ruler["joint"])
    return {
        (b, q): Fraction(gains[b, q], counts[b])
        for b in (0, 1)
        for q in ("class", "amount")
    }


def plan(receipts, allowed, gains, overhead, budget):
    # Keep the highest expected number of additional joint passes at each exact cost.
    # For equal gains and cost, prefer fewer author contacts.
    dp = {0: (Fraction(0), 0, ())}
    for r in receipts:
        nxt = {}
        for spent, (gain, neg_calls, actions) in dp.items():
            for name in ("none",) + allowed:
                c = (
                    0
                    if name == "none"
                    else overhead + (1 if name == "class" else int(r["width"]))
                )
                cost = spent + c
                if cost > budget:
                    continue
                trial = (
                    gain + gains.get((int(r["ruler"]), name), 0),
                    neg_calls - int(name != "none"),
                )
                if cost not in nxt or trial > nxt[cost][:2]:
                    nxt[cost] = (*trial, actions + (name,))
        dp = nxt
    best = max(dp, key=lambda c: (dp[c][0], -c, dp[c][1]))
    return dp[best][2]


def run(a):
    receipts = sorted(readrows(a.receipts), key=lambda r: r["receipt"])
    if len({r["receipt"] for r in receipts}) != len(receipts):
        raise ValueError("Duplicate receipts")
    if any(set(r) != {"ruler", "width", "receipt"} for r in receipts):
        raise ValueError("Unexpected receiver information")
    gains = fit(a.training)
    expanded = fit(a.training, a.partial) if a.partial else None
    extra = (
        [
            (s + "_partial", qs)
            for s, qs in (
                ("mixed", ("class", "amount")),
                ("class_only", ("class",)),
                ("amount_only", ("amount",)),
            )
        ]
        if expanded
        else []
    )
    rows = []
    for overhead in (0, 2):
        budget = len(receipts) * (1 + overhead)
        for label, allowed in (
            ("class_only", ("class",)),
            ("amount_only", ("amount",)),
            ("mixed", ("class", "amount")),
            ("all_class", ()),
            ("all_amount", ()),
            ("no_questions", ()),
            *extra,
        ):
            if allowed:
                actions = plan(
                    receipts,
                    allowed,
                    expanded if label.endswith("_partial") else gains,
                    overhead,
                    budget,
                )
            else:
                actions = [
                    {
                        "all_class": "class",
                        "all_amount": "amount",
                        "no_questions": "none",
                    }[label]
                ] * len(receipts)
            for r, name in zip(receipts, actions, strict=True):
                bits = {"none": 0, "class": 1, "amount": int(r["width"])}[name]
                rows.append(
                    {
                        "receipt": r["receipt"],
                        "ruler": r["ruler"],
                        "width": r["width"],
                        "policy": label,
                        "overhead": overhead,
                        "budget": budget,
                        "action": name,
                        "bits": bits,
                        "cost": bits + overhead * int(bits > 0),
                    }
                )
    write(a.out / "allocation.csv", rows)
    write(
        a.out / "training_gain.csv",
        [
            {
                "ruler": b,
                "question": q,
                "delta_numerator": v.numerator,
                "delta_denominator": v.denominator,
            }
            for (b, q), v in gains.items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("training", "receipts", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--partial", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run(a)
