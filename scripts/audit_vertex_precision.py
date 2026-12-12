"""Audit operational use without conflating floating point roundoff with prediction effects."""

import argparse
import math
from pathlib import Path

import numpy as np
from audit_program_use import FIELDS, audit, read_inputs
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import write

from sewable.gen.stitch_program import expand

TOL_MM = 1e-10


def delta_mm(g, trace):
    original = {x["name"]: x["verts"] for x in g["panels"]}
    a, b = [trace[m]["vertices"] for m in ("equal", "visual_program")]
    if not (set(a) | set(b)) <= set(original):
        raise ValueError("Unknown panel")
    d = 0.0
    for k, t in original.items():
        x, y = [np.asarray(p.get(k, t), float) for p in (a, b)]
        if (
            x.shape != y.shape
            or x.shape != np.shape(t)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Changed or invalid vertices")
        d = max(d, float(np.max(np.abs(x - y))))
    return d


def resolve(kind, case, drawing, rules):
    if kind == "serial":
        scores = case["legal"]["program"]
        key = case["paths"]["legal_program_source"]
    elif kind == "slots":
        scores = case["program"]
        key = "program"
    else:
        raise ValueError("Unknown model")
    trace = case["paths"][key]["trace"]
    base, chosen = scores["equal"], scores["visual_program"]
    extra = {"roundoff_only": 0, "max_equal_delta_mm": 0.0}
    if (
        base["valid"]
        and chosen["valid"]
        and not any(
            op[0] != "seam_equal"
            for op in expand(drawing["geometry"], rules["visual_program"])
        )
    ):
        d = delta_mm(drawing["geometry"], trace)
        extra["max_equal_delta_mm"] = d
        if (
            d > TOL_MM
            or base != chosen
            or trace["equal"]["bad"] != trace["visual_program"]["bad"]
        ):
            raise ValueError("Equal rules changed an outcome")
        if trace["equal"]["vertices"] != trace["visual_program"]["vertices"]:
            extra["roundoff_only"] = 1
            # Use the common coordinates only for the binary comparison. Keep the sealed inputs intact.
            new = {**trace["visual_program"], "vertices": trace["equal"]["vertices"]}
            entry = {**case["paths"][key], "trace": {**trace, "visual_program": new}}
            case = {**case, "paths": {**case["paths"], key: entry}}
    return {**audit(kind, case, drawing, rules), **extra}


def run(kind, pred, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    tables, n = read_inputs(kind, pred, grade, first)
    rows = []
    for i, (drawing, rule) in enumerate(tables["program"][:n], 1):
        path = grade / f"case_{i:03d}.json"
        case = read(path)
        if case["rank"] != i:
            raise ValueError("Changed rank")
        rows.append(
            dict(
                rank=i,
                source=digest(path),
                unseen=case["unseen"],
                **resolve(kind, case, drawing, rule),
            )
        )
    if n == 500 and sum(r["unseen"] for r in rows) != 111:
        raise ValueError("Support")
    totals = []
    for support in ("total", "seen", "unseen"):
        group = [
            r
            for r in rows
            if support == "total" or r["unseen"] == int(support == "unseen")
        ]
        if group:
            totals.append(
                dict(
                    support=support,
                    n=len(group),
                    **{k: sum(r[k] for r in group) for k in (*FIELDS, "roundoff_only")},
                    max_equal_delta_1e18_mm=math.ceil(
                        max(r["max_equal_delta_mm"] for r in group) * 1e18
                    ),
                )
            )
    out.mkdir(parents=True)
    record_json(
        out / "protocol.json",
        {
            "kind": kind,
            "first": first,
            "tolerance_mm": TOL_MM,
            "code": digest(Path(__file__)),
            "source": digest(grade / "protocol.json"),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in ("replay_t2_sources", "audit_program_use")
            },
        },
    )
    record_json(out / "details.json", rows)
    write(out / "summary.csv", totals)
    print("complete", n, len(totals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("serial", "slots"))
    for k in ("pred", "grade", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
