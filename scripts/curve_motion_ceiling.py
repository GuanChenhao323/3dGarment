"""Relax seam reach for mobile arcs and chord-relative Bézier controls. No GT at inference."""

import argparse
import math
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_reach import floor_error, length_interval, min_chord
from summarize_visual_archive import rows
from summarize_visual_mates import write

from sewable.core.geometry import Arc, Line
from sewable.gen.stitch_program import compact

MODES = ("frozen", "arc_mobile", "similar", "mixed")


def scaled(edge, budget=10.0):
    d = edge.pts[-1] - edge.pts[0]
    base = float(np.linalg.norm(d))
    if budget < 0:
        raise ValueError("Negative budget")
    if base <= 1e-9:
        return (0.0, math.inf)
    factor = edge.length() / base
    r = 2 * budget
    return (
        factor * min_chord(d, r),
        factor * math.sqrt(float(d @ d) + 2 * r * max(abs(d)) + r * r),
    )


def ranges(edge):
    same = scaled(edge)
    free = same if isinstance(edge, (Arc, Line)) else length_interval(edge, 10.0, 10.0)
    return {
        "similar": same,
        "arc_mobile": free,
        "mixed": (min(same[0], free[0]), max(same[1], free[1])),
    }


def certify(p, ops, before, frozen):
    by = {m: set() for m in MODES}
    by["frozen"] = set(frozen)
    for i in before:
        op = ops[i]
        a, b = [ranges(p.edge(tuple(v))) for v in op[1:3]]
        for m in MODES[1:]:
            if floor_error(op, a[m], b[m]) > 3.000001:
                by[m].add(i)
    if (
        not by["mixed"] <= by["arc_mobile"] <= by["frozen"] <= set(before)
        or not by["mixed"] <= by["similar"]
    ):
        raise ValueError("Broken bound nesting")
    return {k: sorted(v) for k, v in by.items()}


def run(predicted, rules, old, given, scores, out, pilot):
    inputs = read(predicted / "predictions.json")
    other = read(given / "draw/predictions.json")
    if (
        read(predicted / "protocol.json")["predictions"]
        != digest(predicted / "predictions.json")
        or read(given / "draw/protocol.json")["predictions"]
        != digest(given / "draw/predictions.json")
        or read(scores / "protocol.json")["rules"]
        != digest(given / "rules/protocol.json")
        or read(old / "protocol.json")["paired"]
        != read(scores / "protocol.json")["paired"]
        or read(old / "protocol.json")["rules"] != digest(rules / "protocol.json")
        or read(rules / "protocol.json")["drawing"]
        != digest(predicted / "protocol.json")
    ):
        raise ValueError("Mixed experiment")
    original = [r for r in rows(old / "scores.csv") if r["method"] == "raw"]
    records = []
    cases = []
    for i, (r, s, row) in enumerate(zip(inputs, other, original, strict=True), 1):
        if pilot and i > 8:
            break
        filename = f"case_{i:03d}.json"
        obs = read(scores / filename)
        meta = obs["meta"]
        a, b = read(old / filename)["trace"], obs["trace"]
        if not i == r["rank"] == s["rank"] == int(row["rank"]) == meta["rank"] or meta[
            "n_gt"
        ] != int(row["n_gt"]):
            raise ValueError("Design mismatch")
        if r["status"] != "ok" or s["status"] != "ok":
            raise ValueError("Revisit missing proposal")
        case = {"rank": i, "unseen": meta["unseen"]}
        for label, proposal, ops, before, fixed, complete in (
            (
                "generated",
                r,
                a["oracle"],
                a["before"],
                a["blocked"],
                int(row["complete"]),
            ),
            ("given", s, b["declarations"], b["direct"], b["locked"], 1),
        ):
            p = parse_output(compact(proposal["geometry"]), "geometry")[0]
            by = certify(p, ops, before, fixed)
            if label == "generated" and len(fixed) != int(row["blocked"]):
                raise ValueError("Original changed")
            if label == "given" and len(fixed) != obs["stats"]["raw"]["blocked"]:
                raise ValueError("Direct score changed")
            case[label] = by
            for m in MODES:
                records.append(
                    {
                        "rank": i,
                        "unseen": meta["unseen"],
                        "source": label,
                        "method": m,
                        "n": 1,
                        "complete": complete,
                        "n_seams": len(ops),
                        "over": len(before),
                        "blocked": len(by[m]),
                        "ceiling": int(complete and not by[m]),
                        "lost": int(complete and not fixed and bool(by[m])),
                        "released": int(complete and bool(fixed) and not by[m]),
                    }
                )
        cases.append(case)
        if i % 100 == 0:
            print(i, flush=True)
    if len(cases) != (8 if pilot else 500):
        raise ValueError("Incomplete comparison")
    totals = []
    for support in ("total", "seen", "unseen"):
        for label in ("generated", "given"):
            for m in MODES:
                group = [
                    x
                    for x in records
                    if x["source"] == label
                    and x["method"] == m
                    and (support == "total" or x["unseen"] == int(support == "unseen"))
                ]
                if group:
                    totals.append(
                        {
                            "support": support,
                            "source": label,
                            "method": m,
                            **{
                                k: sum(x[k] for x in group)
                                for k in (
                                    "n",
                                    "complete",
                                    "n_seams",
                                    "over",
                                    "blocked",
                                    "ceiling",
                                    "lost",
                                    "released",
                                )
                            },
                        }
                    )
    out.mkdir(exist_ok=False, parents=True)
    record_json(out / "cases.json", cases)
    write(out / "summary.csv", totals)
    record_json(
        out / "protocol.json",
        {
            "pilot": pilot,
            "code": digest(Path(__file__)),
            "given": digest(scores / "cases.csv"),
            "image": digest(old / "scores.csv"),
            "trace": digest(out / "cases.json"),
        },
    )
    print("complete", len(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("predicted", "rules", "old", "given", "scores", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
