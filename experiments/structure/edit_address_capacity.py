"""Separate missing recipients from seed and address mismatches on generated layouts."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render

from experiments.structure import query_gather_response as prior

REPORT = Path("reports/edit_address_capacity.csv")
STAGES = ("variable", "gather", "direction", "pair", "endpoints", "slots", "panels")


def pair(edge):
    return tuple(sorted(edge))


def panels(edge):
    return tuple(sorted(u[0] for u in edge))


def coverage(changed, variable, sizes, seams, ops):
    if not changed:
        raise ValueError("No response")
    sewn = set()
    joins = set()
    gathers = set()
    for (a, b, _), op in zip(seams, ops, strict=True):
        if a in sewn or b in sewn or a == b:
            raise ValueError("Sewn twice")
        sewn.update((a, b))
        joins.add(pair((a, b)))
        if op and op[0] == "gather":
            gathers.add(((a, b)[op[1]], (a, b)[1 - op[1]]))
    if not variable <= gathers:
        raise ValueError("Wrong variable gather")
    unordered = {pair(e) for e in gathers}
    counts = Counter()
    for e in changed:
        levels = (
            e in variable,
            e in gathers,
            pair(e) in unordered,
            pair(e) in joins,
            all(u in sewn for u in e),
            all(0 <= i < sizes.get(p, 0) for p, i in e),
            all(p in sizes for p, _ in e),
        )
        if list(levels) != sorted(levels):
            raise ValueError("Inconsistent address level")
        for k, ok in zip(STAGES, levels, strict=True):
            counts[k] += int(ok)
    counts["adjacency"] = sum(
        (Counter(map(panels, changed)) & Counter(map(panels, joins))).values()
    )
    if not counts["pair"] <= counts["adjacency"] <= counts["panels"]:
        raise ValueError("Impossible adjacency count")
    return counts


def events(rank, case, p, novel):
    _, seed, peers, edits = case
    v = peers["all"] | ({seed} if seed else set())
    sizes, seams = prior.ordered.named(p)
    for mode, changed in edits:
        if not changed:
            continue
        counts = coverage(changed, v, sizes, seams, p["operations"])
        n = len(changed)
        active = seed in changed
        tied = active and peers["tied"] == changed - {seed}
        if tied and counts["variable"] != n:
            raise ValueError("Tied exceeded available gathers")
        levels = {k: c == n for k, c in counts.items()}
        levels.update(
            tied=tied,
            possible=bool(changed & v),
            active=active,
            filtering=active and levels["variable"] and not tied,
            inactive_available=not active and levels["variable"],
            active_unavailable=active and not levels["variable"],
        )
        yield rank, mode, novel, active, n, levels, counts


def table(rows):
    table = []
    for mode in prior.MODES:
        for group in ("unseen", "novel"):
            for scope in ("all", "active"):
                sub = [
                    r
                    for r in rows
                    if r[1] == mode
                    and (group == "unseen" or r[2])
                    and (scope == "all" or r[3])
                ]
                for j, stage in enumerate(
                    (
                        *STAGES,
                        "adjacency",
                        "tied",
                        "possible",
                        "active",
                        "filtering",
                        "inactive_available",
                        "active_unavailable",
                    )
                ):
                    hits = [r for r in sub if r[5][stage]]
                    new = [
                        r
                        for r in hits
                        if j == 0 or (j < len(STAGES) and not r[5][STAGES[j - 1]])
                    ]
                    table.append(
                        {
                            "endpoint": mode,
                            "group": group,
                            "scope": scope,
                            "stage": stage,
                            "edits": len(sub),
                            "designs": len({r[0] for r in sub}),
                            "full": len(hits),
                            "full_designs": len({r[0] for r in hits}),
                            "first": len(new) if j < len(STAGES) else "",
                            "first_designs": len({r[0] for r in new})
                            if j < len(STAGES)
                            else "",
                            "responses": sum(r[4] for r in sub),
                            "available": sum(r[6][stage] for r in sub)
                            if stage in (*STAGES, "adjacency")
                            else "",
                        }
                    )
    return table


def run(root, paired, refs, source, full, published):
    cases = []
    rows = []
    novel = 0
    for i, a, q, p, ref, g in prior.inputs(root, paired, refs, source, full):
        case = prior.evaluate(a, q, p, ref, g)
        cases.append(case)
        novel += g["novel"]
        rows.extend(events(i, case, p, g["novel"]))
    if full and (
        render(prior.tables(cases)) != prior.REPORT.read_bytes() or novel != 42
    ):
        raise ValueError("Changed response history")
    data = render(table(rows))
    if full and published and data != REPORT.read_bytes():
        raise ValueError("Capacity report drift")
    print(data.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "source"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
