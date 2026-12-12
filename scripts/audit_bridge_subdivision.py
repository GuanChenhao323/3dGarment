"""Oracle bound for splitting shared endpoints once per incident stitch, preserving all stitch pairs."""

import argparse
from collections import defaultdict
from itertools import permutations, product
from math import factorial, prod
from pathlib import Path

from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from score_stitch_program import reference
from stitch_topology import contour_key, decoded
from summarize_visual_archive import rows
from summarize_visual_mates import write

from sewable.gen.schema import text_to_pattern


def compare(a, s, b, g):
    incidence = defaultdict(list)
    for j, (x, y, _) in enumerate(s):
        if x == y:
            raise ValueError("Self-paired endpoint")
        for v in (x, y):
            incidence[v].append(j)
    offsets = {}
    h = {}
    for k, n in a.items():
        size = 0
        for i in range(n):
            offsets[k, i] = size
            size += max(1, len(incidence[k, i]))
        h[k] = size
    groups = {v: ids for v, ids in incidence.items() if len(ids) > 1}
    if not groups:
        raise ValueError("Expected a collision")

    def compatible(z):
        return len(s) == len(g) and sorted(z.values()) == sorted(b.values())

    result = {
        "same_panels": int(len(a) == len(b)),
        "same_stitches": int(len(s) == len(g)),
        "same_sizes": int(sorted(a.values()) == sorted(b.values())),
        "split_sizes": int(sorted(h.values()) == sorted(b.values())),
        "as_is_counts": int(compatible(a)),
        "split_counts": int(compatible(h)),
        "tested_orders": 0,
        "valid_orders": 0,
        "possible": 0,
    }
    if not compatible(h):
        return result
    target = contour_key(b, g)
    count = prod(factorial(len(ids)) for ids in groups.values())
    if count > 100000:
        raise ValueError("Too many orders for an exhaustive certificate")
    for orders in product(*(permutations(ids) for ids in groups.values())):
        extra = {
            (v, j): position
            for v, order in zip(groups, orders, strict=True)
            for position, j in enumerate(order)
        }

        def slot(v, j, extra=extra):
            return (v[0], offsets[v] + extra.get((v, j), 0))

        split = [(slot(x, j), slot(y, j), f) for j, (x, y, f) in enumerate(s)]
        result["valid_orders"] += int(contour_key(h, split) == target)
        result["tested_orders"] += 1
    result["possible"] = int(result["valid_orders"] > 0)
    return result


def run(source, scores, connectivity, refs, out):
    meta = read(scores / "protocol.json")
    if (
        digest(refs) != meta["reference"]
        or digest(scores / "scores.csv")
        != read(connectivity / "protocol.json")["scores"]
    ):
        raise ValueError("Wrong frozen references")
    wanted = {}
    for r in rows(connectivity / "cases.csv"):
        if r["reused"] != "1":
            continue
        i = int(r["rank"])
        path = source / f"case_{i:03d}.json"
        if digest(path) != meta["cases"][i - 1]:
            raise ValueError("Substitution")
        item = read(path)
        wanted[item["garment_id"]] = item
    if len(wanted) != 46:
        raise ValueError("Wrong collision cohort")
    table = []
    for r in records(refs):
        if r["garment_id"] not in wanted:
            continue
        item = wanted.pop(r["garment_id"])
        if r["split"] != "test":
            raise ValueError("Wrong split")
        src = text_to_pattern(item["raw"])[0]
        gt = reference(r)[0]
        table.append({"rank": item["rank"], **compare(*decoded(src), *decoded(gt))})
    if wanted:
        raise ValueError("Missing references")
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "connectivity": digest(connectivity / "cases.csv"),
            "refs": meta["reference"],
        },
    )
    write(out / "cases.csv", table)
    write(
        out / "summary.csv",
        [
            {
                "n": len(table),
                **{k: sum(row[k] for row in table) for k in table[0] if k != "rank"},
            }
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "scores", "connectivity", "refs", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
