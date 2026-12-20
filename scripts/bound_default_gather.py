"""Bound a default multiplier and an independently assigned per-garment variable."""

import argparse
import itertools
import math
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path

from bound_gather_context import PRED, SEAL
from bound_monotone_gathers import MIN, intervals
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_program_peers import archive
from predict_gather_context import CONTEXT
from predict_stitch_program import digest
from seam_fragments import signature

PLAN = Path("docs/default-gather.md")
METHODS = ("ratio", *CONTEXT)


def minimum(req):
    points = []
    proof = []
    for lo, hi in sorted(req, key=lambda r: r[1]):
        if lo > hi or lo < MIN:
            raise ValueError("Bad interval")
        if lo > (points[-1] if points else MIN):
            points.append(hi)
            proof.append((lo, hi))
    if any(b >= c for (_, b), (c, _) in itertools.pairwise(proof)) or not all(
        any(a <= v <= b for v in [MIN, *points]) for a, b in req
    ):
        raise ValueError("Invalid disjoint witness")
    brute = any(
        all(lo <= MIN or lo <= v <= hi for lo, hi in req)
        for v in [MIN, *[hi for _, hi in req]]
    )
    if brute != (len(points) <= 1):
        raise ValueError("Incorrect one-value bound")
    return points


def valid(rows, cut):
    lo = MIN
    hi = None
    for x, a, b in rows:
        if cut is not None and x <= cut:
            if a > MIN:
                return False
        else:
            lo = max(lo, a)
            hi = b if hi is None else min(hi, b)
    return hi is None or lo <= hi


def switches(rows):
    grid = sorted({x for x, _, _ in rows})
    flags = [valid(rows, v) for v in [None, *grid]]
    return {"grid": [[z, str(x)] for z, x in grid], "pass": flags}


def single(a, raw):
    if any(r["kind"] == "ease" and not r["original"] for r in a):
        return None
    if {tuple(r["u"]) for r in a if r["kind"] == "gather"} != set(raw):
        raise ValueError("Changed gathers")
    rows = {k: [] for k in METHODS}
    req = []
    for r in a:
        if r["kind"] != "gather" or not r["y"]:
            continue
        ((ratio, lo, hi),) = intervals([r], "generated", "fixed")
        req.append((lo, hi))
        rows["ratio"].append((ratio, lo, hi))
        for k, z in raw[tuple(r["u"])].items():
            rows[k].append(((0, Fraction(z)), lo, hi))
    points = minimum(req)
    return {
        "values": list(map(str, points)),
        "scores": {k: switches(r) for k, r in rows.items()},
    }


def thresholds(group, k):
    designs = []
    cuts = set()
    for r in group:
        options = []
        for a in r["assignments"]:
            record = a["scores"][k]
            grid = [(z, Fraction(x)) for z, x in record["grid"]]
            cuts.update(grid)
            options.append((grid, record["pass"]))
        designs.append(options)

    def total(cut):
        return sum(
            any(v[0 if cut is None else bisect_right(grid, cut)] for grid, v in options)
            for options in designs
        )

    personal = sum(any(any(v) for grid, v in options) for options in designs)
    shared = max(total(x) for x in [None, *sorted(cuts)])
    fixed = total((0, MIN if k == "ratio" else Fraction(math.log(1.1))))
    if not fixed <= shared <= personal:
        raise ValueError("Invalid capacity order")
    return personal, shared, fixed


def tables(rows):
    counts = []
    scores = []
    for sub, n in [("overall", 500), ("nonmodal", 303), ("other", 197)]:
        g = [
            r for r in rows if sub == "overall" or r["nonmodal"] == (sub == "nonmodal")
        ]
        if len(g) != n:
            raise ValueError("Subset drift")
        eligible = [r for r in g if r["assignments"]]
        nums = [min(len(a["values"]) for a in r["assignments"]) for r in eligible]
        meta = {
            "subset": sub,
            "n": n,
            "roles": sum(r["roles"] for r in g),
            "eligible": len(nums),
            "one_or_less": sum(x <= 1 for x in nums),
        }
        counts.append(
            {
                **meta,
                "zero": nums.count(0),
                "one": nums.count(1),
                "two": nums.count(2),
                "three": nums.count(3),
                "more": sum(x >= 4 for x in nums),
                "max": max(nums),
            }
        )
        for k in METHODS:
            personal, shared, fixed = thresholds(eligible, k)
            if not nums.count(0) <= personal <= meta["one_or_less"]:
                raise ValueError("Free assignment mismatch")
            scores.append(
                {
                    **meta,
                    "method": k,
                    "personal": personal,
                    "shared": shared,
                    "fixed": fixed,
                }
            )
    return {"defaults_levels.csv": counts, "defaults_switches.csv": scores}


def run(root, first, published):
    path = root / "gather_witnesses"
    src = root / "gather_context"
    out = root / "default_gather"
    _, pi = inputs(src, "all", "predict_gather_context")
    meta, wi = inputs(path, "all", "enumerate_gather_witnesses")
    if digest(src / "all/done.json") != PRED or digest(path / "all/done.json") != SEAL:
        raise ValueError("Unsealed inputs")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "pred": PRED,
        "maps": SEAL,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "bound_monotone_gathers",
                    "bound_gather_context",
                    "predict_gather_context",
                    "enumerate_gather_witnesses",
                )
            ),
        },
    }

    def sig(name):
        return [pi[name], wi[name]]

    if published:
        record, index = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, index, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Archive mismatch")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced default gather bounds")
        return

    def one(i, name):
        r = checked(path, wi, i)
        p = checked(src, pi, i)
        raw = {tuple(x["donor"]): x["raw"] for x in p["scores"] or []}
        if len(raw) != len(p["scores"] or []):
            raise ValueError("Repeated endpoint")
        maps = r["maps"].get("shape", [])
        data = [s for a in maps if (s := single(a, raw)) is not None]
        return {
            "input": sig(name),
            "roles": int(bool(maps)),
            "nonmodal": r["nonmodal"],
            "assignments": data,
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
