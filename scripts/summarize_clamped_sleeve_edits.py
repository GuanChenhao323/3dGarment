"""Audit paired program edits, including reuse of the very same packet across requests."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def outcomes(table, key, name, method, budget, steps):
    selected = [table[(*key, name, method, budget, step)] for step in steps]
    return tuple(
        all(int(r[col]) for r in selected) for col in ("repair", "edit", "joint")
    )


def index(data):
    return {
        (
            int(r["rank"]),
            r["history"],
            r["input"],
            r["method"],
            int(r.get("budget", 0)),
            float(r.get("delta", 0.05)),
        ): r
        for r in data
    }


def run(a):
    data = read(a.actions)
    valid = {int(r["rank"]) for r in read(a.screen) if r["legal"] == "1"}
    encoded = "budget" in data[0]
    if encoded:
        methods = (
            "paper",
            "branch_only",
            "length_only",
            "limit_only",
            "split",
            "branch_record",
            "exact",
        )
        names = ("source_cut", "interactive3")
        budgets = (4, 8, 12)
        deltas = (0.025, 0.05)
    else:
        methods = (
            "unchanged",
            "linear",
            "paper",
            "length_only",
            "limit_only",
            "both",
            "both_fixed_cuff",
        )
        names = ("source_cut", "midpoint", "interactive3")
        budgets = (0,)
        deltas = (0.05,)
    table = index(data)
    previous = None
    if a.previous_decoder:
        if not encoded:
            raise ValueError("Only source archive results can be compared")
        before = read(a.previous_decoder)
        previous = index(before)
        if len(before) != len(previous) or set(previous) != set(table):
            raise ValueError("Archive input grids differ")
        for key, row in table.items():
            fields = ["symbol", "sent_bits", "repair"]
            upper_limit_symbol = (
                row["method"] == "branch_record"
                and int(row["symbol"]) >> (int(row["budget"]) - 1) == 1
            )
            if upper_limit_symbol or row["method"] in {
                "exact",
                "branch_only",
                "paper",
                "limit_only",
            }:
                fields.extend(["edit", "joint", "sleeve_upper_mm", "other_upper_mm"])
            if any(row[f] != previous[key][f] for f in fields):
                raise ValueError("Changed source packet, input or unmodified control")
    roster = [(n, h) for n in sorted(valid) for h in ("shorter", "longer")]
    if len(table) != len(data) or set(table) != {
        (*k, n, m, b, d)
        for k in roster
        for n in names
        for m in methods
        for b in budgets
        for d in deltas
    }:
        raise ValueError("Incomplete registered matrix")
    for (rank, h, n, m, b, d), r in table.items():
        if int(r["joint"]) != int(r["repair"]) * int(r["edit"]):
            raise ValueError("Invalid execution flag")
        if encoded:
            for col in ("sent_bits", "symbol"):
                if r[col] != table[rank, h, "source_cut", m, b, 0.05][col]:
                    raise ValueError("Source packet depends on future input or edit")
            if m not in ("paper", "branch_only", "exact") and (
                int(r["sent_bits"]) != b or not (0 <= int(r["symbol"]) < 2**b)
            ):
                raise ValueError("Wrong archive bit budget")
    output = []
    for n in names:
        for m in methods:
            for b in budgets:
                for label, steps in [(str(d), [d]) for d in deltas] + (
                    [("both", deltas)] if encoded else []
                ):
                    repaired = edited = joint = gains = losses = split_gains = (
                        split_losses
                    ) = full_designs = 0
                    decoder_gains = decoder_losses = 0
                    passed = {}
                    for k in roster:
                        rp, ed, val = outcomes(table, k, n, m, b, steps)
                        base = outcomes(
                            table, k, n, "paper" if encoded else "linear", b, steps
                        )[2]
                        paired = (
                            outcomes(table, k, n, "split", b, steps)[2]
                            if encoded
                            else base
                        )
                        repaired += rp
                        edited += ed
                        joint += val
                        gains += val > base
                        losses += val < base
                        split_gains += val > paired
                        split_losses += val < paired
                        if previous is not None:
                            old = outcomes(previous, k, n, m, b, steps)[2]
                            decoder_gains += val > old
                            decoder_losses += val < old
                        passed[k] = val
                    full_designs = sum(
                        passed[k, "shorter"] and passed[k, "longer"] for k in valid
                    )
                    output.append(
                        {
                            "cohort": a.cohort,
                            "input": n,
                            "method": m,
                            "budget": b if encoded else None,
                            "request": label,
                            "designs": len(valid),
                            "histories": len(roster),
                            "repair": repaired,
                            "edit": edited,
                            "joint": joint,
                            "both_histories_per_design": full_designs,
                            "gains_vs_baseline": gains,
                            "losses_vs_baseline": losses,
                            "gains_vs_split": split_gains if encoded else None,
                            "losses_vs_split": split_losses if encoded else None,
                        }
                    )
                    if previous is not None:
                        output[-1].update(
                            gains_vs_previous=decoder_gains,
                            losses_vs_previous=decoder_losses,
                        )
    with TemporaryDirectory(dir=a.output.parent) as td:
        path = Path(td) / "scores.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(output)
        path.replace(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort")
    for key in ("screen", "actions", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--previous-decoder", type=Path)
    run(p.parse_args())
