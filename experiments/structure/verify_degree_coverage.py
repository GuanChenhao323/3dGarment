"""Independently replay seam assignments and compare decoded costs to all known alternatives."""

import argparse
import math
from collections import Counter
from pathlib import Path

from anonymous_pattern import name, plan
from draw_port_stream import checked
from predict_stitch_program import digest, read

from experiments.structure import degree_coverage as dc


def properties(item):
    v = item["candidate"]
    sizes, links = dc.core.structure(item["plan"]["graph"])
    names, out, _ = plan(v["actions"])
    order = {p: name(i) for i, p in enumerate(sorted(sizes))}
    if set(names) != set(order.values()):
        raise ValueError("Panel drift")

    def encode(p):
        return order[p[0]], p[1]

    expected = sorted((encode(a), encode(b), f) for a, b, f in links)
    if expected != sorted((tuple(a), tuple(b), f) for a, b, f in out):
        raise ValueError("Decoded seam mismatch")
    used = set()
    counts = Counter()
    pairs = Counter()
    for a, b, _ in links:
        for p, i in (a, b):
            if not 0 <= i < sizes[p] or (p, i) in used:
                raise ValueError("Port reused")
            used.add((p, i))
            counts[p] += 1
        pairs[tuple(sorted((a[0], b[0])))] += 1
    # Also check donor and operation syntax at every generated address.
    dc.core.policy(item["plan"], "named")
    return {
        "key": (tuple(sorted(sizes)), tuple(sorted(pairs.items()))),
        "degree": {p: counts[p] for p in sizes},
        "cost": float(v["fine"]),
    }


def replay(pools):
    rows = {k: [properties(v) for v in seq["items"]] for k, seq in pools.items()}
    all_items = [item for seq in rows.values() for item in seq]
    slots = set().union(*(v["degree"].keys() for v in all_items))
    total = 0
    comparisons = 0
    for arm, items in rows.items():

        def states(v, arm=arm):
            if arm == "original":
                return set()
            s = v["degree"]
            return {(p, p in s if arm == "presence" else s.get(p, -1)) for p in slots}

        seen = set()
        blocked = set()
        if not 1 <= len(items) <= 4 or (len(items) == 4) != (
            pools[arm]["stop"] == "width"
        ):
            raise ValueError("Invalid list size")
        for chosen in items:
            if chosen["key"] in blocked:
                raise ValueError("Repeated multigraph")

            def value(v, states=states, seen=seen):
                return v["cost"] - math.log(4.0) * len(states(v) - seen)

            accepted = value(chosen)
            for v in all_items:
                if v["key"] not in blocked:
                    comparisons += 1
                    if value(v) < accepted - 1.0e-5:
                        raise ValueError("Better known feasible choice")
            blocked.add(chosen["key"])
            seen.update(states(chosen))
            total += 1
    return total, comparisons


def run(root, first):
    p = root / "degree_coverage/predict"
    part = "first" if first else "all"
    dc.base.check(p, part)
    cfg = read(p / "protocol.json")
    if cfg["code"] != digest(Path(dc.__file__)) or cfg["spec"] != digest(dc.SPEC):
        raise ValueError("Different run")
    files = read(p / part / "done.json")["files"]
    if len(files) != (8 if first else 500):
        raise ValueError("Different cohort")
    n = m = 0
    for i in range(1, len(files) + 1):
        row = checked(p, files, i)
        if row["rank"] != i:
            raise ValueError("Wrong order")
        a, b = replay(row["outputs"])
        n += a
        m += b
    print(
        part,
        len(files),
        n,
        "proposals",
        m,
        "comparisons",
        digest(p / part / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
