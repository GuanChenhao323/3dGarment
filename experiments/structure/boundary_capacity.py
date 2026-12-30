"""Check capacity for arbitrary rewiring, with independent reference information."""

import argparse
import json
from collections import Counter
from pathlib import Path

from anonymous_pattern import END, NEXT
from predict_stitch_program import digest, read
from stitch_topology import structure

from experiments.structure import stitch_range as prior

STUDY = "boundary_capacity"
ARCHIVES = {
    **prior.ARCHIVES,
    prior.STUDY: "100a09d2bdf862cd6720d551f4bb7fc128a893141bc0362aa36ff030cffff58e",
}
store = prior.gen.store


def deficit(capacity, demand):
    return sum(
        max(d - c, 0) for c, d in zip(sorted(capacity), sorted(demand), strict=True)
    )


def sizes(plan):
    a = []
    n = 0
    for t in plan["actions"]:
        if t in (NEXT, END):
            a.append(n)
            n = 0
        else:
            n += 1
    if n or len(a) != len(plan["slots"]) or min(a) < 3:
        raise ValueError("Invalid roster")
    return a


def inspect(candidates, demand, boundary):
    if len(demand) != len(boundary) or deficit(boundary, demand):
        raise ValueError("Invalid target")
    pair = [(c, k) for c, k in candidates if len(c) == len(demand)]
    need = sum(demand)
    if need % 2:
        raise ValueError("Odd degree sum")
    best = min((deficit(c, demand) for c, k in pair), default=None)
    return {
        "roster": int(bool(pair)),
        "total": int(any(sum(c) >= need for c, k in pair)),
        "per_panel": int(best == 0),
        "exact_sizes": int(any(sorted(c) == sorted(boundary) for c, k in pair)),
        "add_bound": int(
            any(2 * k < need <= sum(c) and not deficit(c, demand) for c, k in pair)
        ),
        "extra": best or 0,
        "one": int(best == 1),
        "two_plus": int(best is not None and best > 1),
    }


def analyze(items, sig, ref):
    *inputs, r = items
    hashes = {k: sig[k] for k in prior.ARCHIVES}
    if r["input"] != hashes or prior.evaluate(inputs, hashes, ref) != {
        k: r[k] for k in ("novel", "unseen", "missing", "results")
    }:
        raise ValueError("Range drift")
    height, old, new, _, changes, _, _ = inputs
    plans = [height["plans"]["height"], *old["plans"].values(), *new["plans"].values()]
    for arm in prior.gen.ARMS:
        plans.extend(changes["plans"][arm]["entries"][1:])
    boundary, links = structure(json.loads(ref["geometry_text"]))
    degrees = Counter(x[0] for a, b, _ in links for x in (a, b))
    if not degrees.keys() <= boundary.keys() or any(
        degrees[k] > v for k, v in boundary.items()
    ):
        raise ValueError("Address drift")
    target = [degrees[k] for k in boundary]
    result = inspect(
        [(sizes(p), len(p["stitches"])) for p in plans], target, list(boundary.values())
    )
    missed = 1 - r["results"]["pool"]["hit"]
    if missed and (
        result["roster"] != r["results"]["pool"]["roster"]
        or result["add_bound"] > r["results"]["pool"]["can_add"]
    ):
        raise ValueError("Mismatch")
    return {
        **{k: r[k] for k in ("missing", "novel", "unseen")},
        "missed": missed,
        "result": result,
    }


def tables(rows):
    out = []
    for group, n in {**prior.grade.old.SUPPORT, "missing": 26}.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Cohort drift")
        for part in ("all", "miss"):
            z = [r["result"] for r in seq if part == "all" or r["missed"]]
            out.append(
                {
                    "group": group,
                    "part": part,
                    "n": len(z),
                    **{k: sum(a[k] for a in z) for k in z[0]},
                }
            )
    return {"boundary_capacity.csv": out}


def run(root, paired, refs, full, published):
    meta = read(root / prior.STUDY / "protocol.json")
    cfg = root / prior.grade.STUDY / "protocol.json"
    if (
        meta["code"] != digest(Path(prior.__file__))
        or meta["parent"] != digest(cfg)
        or read(cfg)["paired"] != digest(paired / "paired.json")
        or read(cfg)["refs"] != digest(refs)
    ):
        raise ValueError("Wrong inputs")
    tag = {
        "code": digest(Path(__file__)),
        "archives": ARCHIVES,
        "spec": digest(Path("docs/boundary-capacity.md")),
        "modules": [digest(Path(m.__file__)) for m in (prior, prior.audit, store)],
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = prior.grade.old.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: analyze(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
