"""Replay deployable choices between a strict solve and a type-pooled tolerance solve."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compare_repair_policies import comparison, summarize
from trace_sparse_repairs import by_id


def select(signals, policy):
    feasible = [k for k, (ok, _) in signals.items() if ok]
    if not feasible:
        return "fallback"
    if policy == "least_peak_move":
        return min(feasible, key=lambda k: signals[k][1])
    preferred = {"strict_first": "strict", "pooled_first": "pooled"}[policy]
    return preferred if preferred in feasible else feasible[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("strict", "pooled", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    args = ap.parse_args()
    strict, pooled = by_id(args.strict), by_id(args.pooled)
    if list(strict) != list(pooled) or len(strict) != 488:
        raise ValueError("Expected the same 488 post-pilot records")
    choices = ("strict_first", "pooled_first", "least_peak_move")
    arms = {name: [] for name in ("strict", "pooled", *choices)}
    decisions = {name: Counter() for name in choices}
    rows = []
    for gid in strict:
        left, right = strict[gid], pooled[gid]
        if left["raw"] != right["raw"] or right.get("band_source") != "pooled":
            raise ValueError("Incompatible source experiments")
        options = {
            k: r["arms"]["group_l1_0.98"]
            for k, r in (("strict", left), ("pooled", right))
        }
        signals = {k: (r["feasible"], r.get("max_move_mm")) for k, r in options.items()}
        chosen = {k: select(signals, k) for k in choices}
        raw = left["raw"]
        fallback = {"feasible": False, "joint": False, "geometry": raw}
        for name, entries in arms.items():
            if name in choices:
                pick = chosen[name]
                decisions[name][pick] += 1
            else:
                pick = name
            result = fallback if pick == "fallback" else options[pick]
            entries.append(
                {
                    **result,
                    "preserved_joint": result["joint"]
                    and result["geometry"]["mae_mm"] <= raw["mae_mm"] + 1e-6,
                }
            )
        rows.append({"id": gid, "choices": chosen})
    out = {
        "summary": {k: summarize(v) for k, v in arms.items()},
        "decisions": decisions,
        "paired_vs_strict": {k: comparison(arms[k], arms["strict"]) for k in choices},
        "records": rows,
    }
    with args.out.open("x") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
