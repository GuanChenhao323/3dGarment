"""Score source/receipt-time policies on the same design, explicitly separating v2 training exposure."""

import argparse
from pathlib import Path

from summarize_complete_published_frozen import index, read, write


def run(a):
    results = index(read(a.strict) + read(a.ease) + read(a.archive))
    roles = ("plain", "gather")
    conds = ("intact", "substituted")
    methods = (
        "model",
        "model_upper",
        "received_ruler",
        "archive_model",
        "archive_ruler",
        "archived_class",
    )
    exposure = {}
    for (n, h, c, m), r in results.items():
        if "training_design_overlap" not in r:
            continue
        bit = r["training_design_overlap"]
        if bit not in ("1", "0") or exposure.setdefault((n, h), bit) != bit:
            raise ValueError("Exposure varies across conditions or methods")
    counts = {
        "plain": a.plain_count if a.plain_count is not None else a.pairs,
        "gather": a.pairs,
    }
    expected = {(n, h) for h in roles for n in range(1, counts[h] + 1)}
    if set(exposure) != expected or any(
        (n, h, c, m) not in results for n, h in expected for c in conds for m in methods
    ):
        raise ValueError("Missing matched design or decision")
    if sum(x == "0" for x in exposure.values()) != a.expected_unseen:
        raise ValueError("Unexpected number of training-unseen source designs")
    scores = []
    pairs = []
    for split, train in (("all", None), ("unseen", "0"), ("seen", "1")):
        for history in ("both", *roles):
            designs = [
                (n, h)
                for n, h in sorted(expected)
                if history in ("both", h) and train in (None, exposure[n, h])
            ]
            if not designs:
                continue
            for condition in ("both", *conds):
                cs = conds if condition == "both" else (condition,)
                for method in methods:
                    rs = [results[n, h, c, method] for n, h in designs for c in cs]
                    scores.append(
                        {
                            "split": split,
                            "history": history,
                            "condition": condition,
                            "method": method,
                            "designs": len(designs),
                            "handoffs": len(rs),
                            "correct": sum(int(r["correct"]) for r in rs),
                            "gather_called_plain": sum(
                                r["history"] == "gather" and r["selected"] == "0"
                                for r in rs
                            ),
                            "plain_called_gather": sum(
                                r["history"] == "plain" and r["selected"] == "1"
                                for r in rs
                            ),
                            "undecided": sum(r["selected"] == "" for r in rs),
                            "repair": sum(int(r["repair"]) for r in rs),
                            "edit": sum(int(r["edit"]) for r in rs),
                            "joint": sum(int(r["joint"]) for r in rs),
                        }
                    )
                for method, base in (
                    ("archive_model", "model_upper"),
                    ("archive_model", "archive_ruler"),
                    ("model_upper", "received_ruler"),
                ):
                    deltas = [
                        [
                            int(results[n, h, c, method]["joint"])
                            - int(results[n, h, c, base]["joint"])
                            for c in cs
                        ]
                        for n, h in designs
                    ]
                    pairs.append(
                        {
                            "split": split,
                            "history": history,
                            "condition": condition,
                            "method": method,
                            "baseline": base,
                            "designs": len(designs),
                            "gained_handoffs": sum(v > 0 for d in deltas for v in d),
                            "lost_handoffs": sum(v < 0 for d in deltas for v in d),
                            "net_positive_designs": sum(sum(d) > 0 for d in deltas),
                            "net_negative_designs": sum(sum(d) < 0 for d in deltas),
                        }
                    )
    write(a.summary, scores)
    write(a.paired, pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("strict", "ease", "archive", "summary", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--pairs", type=int, required=True)
    p.add_argument(
        "--plain-count",
        type=int,
        help="Actual number of plain designs if the registered pool was exhausted",
    )
    p.add_argument("--expected-unseen", type=int, required=True)
    run(p.parse_args())
