"""Count recoverable cases under hypothetical perfect selection of the sealed candidates."""

import argparse
from collections import Counter
from pathlib import Path

from grade_assignment_prior import digest
from report_assignment_prior import LEVELS, SUPPORT, load_rows, save

SOURCE = "c679cde7b5f6fa0dc9acb905df666e86ff3cd7899bbb6eaf39d990d460022a00"
STEPS = ("valid", "complete", "full_rule", "feasible")


def ceiling(rows, levels, all_plans):
    counts = Counter()
    for r in rows:
        candidates = r["results"] if all_plans else r["results"][:1]
        by_design = [p["scores"][k] for p in candidates for k in levels]
        for m in STEPS:
            counts[m] += int(any(z[m] for z in by_design))
        counts["initial_clean_feasible"] += int(
            any(z["feasible"] and not z["cut_fail"] for z in by_design)
        )
    return dict(counts)


def obstruction(p, k):
    z = p["scores"][k]
    for m in STEPS:
        if not z[m]:
            if m == "feasible":
                t = p["proofs"][k]["radius"]
                if t is None:
                    return "no_solution"
                if t <= 10.00001:
                    raise ValueError("Wrong radius")
                return "over20" if t > 20 else "over10"
            return m
    return "ready"


def tables(rows):
    counts = []
    shifts = []
    for sub, n in SUPPORT.items():
        g = [r for r in rows if sub == "all" or r[sub]]
        if len(g) != n or any(r["runs"]["base"] != 0 for r in g):
            raise ValueError("Cohort")
        for label, levels, all_plans in (
            ("role", ["role"], False),
            ("either", ["role", "combined"], False),
            ("four", LEVELS, False),
            ("all", LEVELS, True),
        ):
            counts.append(
                {
                    "subset": sub,
                    "n": n,
                    "choices": label,
                    **ceiling(g, levels, all_plans),
                }
            )
        c = Counter()
        for r in g:
            p = r["results"][0]
            a, b = [obstruction(p, k) for k in ("role", "combined")]
            c[a, b] += 1
        for (a, b), v in sorted(c.items()):
            shifts.append({"subset": sub, "n": n, "role": a, "combined": b, "count": v})
    return {"assignprior_pool.csv": counts, "assignprior_stages.csv": shifts}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    a = p.parse_args()
    out = a.root / "assignment_grade/all"
    if digest(out / "done.json") != SOURCE:
        raise ValueError("Changed score set")
    save(out, tables(load_rows(a.root)), a.published)
