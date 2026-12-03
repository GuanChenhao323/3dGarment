"""Score frozen per-handoff question priorities against the executed CAD table."""

import argparse
import csv
from pathlib import Path

from test_shared_sleeve_reach_families import save


def score(priorities, cad):
    with cad.open() as f:
        evaluated = {
            (int(r["rank"]), r["history"], r["condition"], r["method"]): r
            for r in csv.DictReader(f)
        }
    with priorities.open() as f:
        proposals = list(csv.DictReader(f))
    methods = {
        "shape": lambda r: (float(r["sensitivity"]),),
        "text_then_shape": lambda r: (int(r["text_conflict"]), float(r["sensitivity"])),
        "text_confidence": lambda r: (float(r["signed_conflict"]),),
        "gather_first": lambda r: (int(r["ruler"]),),
        "plain_first": lambda r: (-int(r["ruler"]),),
    }
    rows = []
    decisions = []
    for block in (1, 2):
        for single in (False, True):
            subset = [
                r
                for r in proposals
                if int(r["block"]) == block and (not single or int(r["keep_one"]))
            ]
            k = len(subset) // 4
            assert len(subset) == (24 if single else 48)
            keys = [(int(r["rank"]), r["history"], r["condition"]) for r in subset]
            baseline = [
                int(evaluated[key + ("received_ruler",)]["joint"]) for key in keys
            ]
            answered = [
                int(evaluated[key + ("bit_received_ratio",)]["joint"]) for key in keys
            ]
            assert all(
                int(r["ruler"]) == int(evaluated[key + ("received_ruler",)]["selected"])
                for key, r in zip(keys, subset, strict=True)
            )
            delta = [a - b for b, a in zip(baseline, answered, strict=True)]
            base = {
                "block": block,
                "one_per_design": int(single),
                "n": len(keys),
                "unqueried": sum(baseline),
                "all_answered": sum(answered),
            }
            for method, priority in methods.items():
                order = sorted(
                    range(len(subset)),
                    key=lambda i: (
                        tuple(-v for v in priority(subset[i])) + (subset[i]["tie"],)
                    ),
                )
                selected = set(order[:k])
                changes = [delta[i] for i in selected]
                rows.append(
                    base
                    | {
                        "method": method,
                        "questions": k,
                        "joint": sum(baseline) + sum(changes),
                        "gains": changes.count(1),
                        "losses": changes.count(-1),
                    }
                )
                for i in range(len(keys)):
                    n, h, c = keys[i]
                    decisions.append(
                        {
                            "block": block,
                            "one_per_design": int(single),
                            "method": method,
                            "rank": n,
                            "history": h,
                            "condition": c,
                            "ask": int(i in selected),
                            "joint": answered[i] if i in selected else baseline[i],
                        }
                    )
            frac = k / len(keys)
            for method, changes in [
                ("uniform_expectation", [frac * d for d in delta]),
                ("oracle_budget", sorted(delta, reverse=True)[:k]),
            ]:
                rows.append(
                    base
                    | {
                        "method": method,
                        "questions": k,
                        "joint": sum(baseline) + sum(changes),
                        "gains": sum(max(0, d) for d in changes),
                        "losses": sum(max(0, -d) for d in changes),
                    }
                )
    return rows, decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("priorities", type=Path)
    p.add_argument("cad", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, decisions = score(a.priorities, a.cad)
    save(a.out / "summary.csv", rows)
    save(a.out / "decisions.csv", decisions)
