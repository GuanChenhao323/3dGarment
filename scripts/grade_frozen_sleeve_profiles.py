"""Translate frozen seam operators into sleeve decisions on the registered received CAD."""

import argparse
import csv
import json
import math
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from bound_pattern_contour_distance import contour_bounds
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from test_three_sleeve_actions import measure
from test_transverse_sleeve_tape import released_task


def interval(ops, edge):
    key = pair(edge["sleeve"], edge["torso"])
    hits = ops.get(key, [])
    if len(hits) != 1:
        return "ambiguous" if hits else "missing", None
    op = hits[0]
    name = op[0]
    if name == "seam_equal":
        return name, (1.0, 1.0)
    if (
        name not in ("gather", "ease")
        or len(op) != 4
        or type(op[3]) not in (int, float)
        or not math.isfinite(op[3])
    ):
        return "invalid", None
    lo, hi = (op[3], op[3]) if name == "gather" else (1.0, 1.0 + op[3])
    if lo < 1 or hi < lo:
        return "invalid", None
    if op[1] != edge["sleeve"]:
        return "reverse_" + name, (1 / hi, 1 / lo)
    return name, (lo, hi)


def decode(text, edges, weights, upper):
    try:
        ops = relations(text)
        halves = [interval(ops, edges[h]) for h in ("f", "b")]
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        halves = [("invalid", None)] * 2
    intervals = [r for _, r in halves]
    names = [n for n, _ in halves]
    if None in intervals:
        return names, None
    bounds = [
        sum(r[i] * w for r, w in zip(intervals, weights, strict=True)) / sum(weights)
        for i in (0, 1)
    ]
    lo, hi = max(1.0, bounds[0]), min(upper, bounds[1])
    if lo > hi + 1e-10:
        return names, None
    return names, (min(lo, upper), max(hi, 1.0))


def predictor(a, proto):
    root = a.out / "pred"
    batch = read(root / "batch_protocol.json")
    frozen = read(a.baseline)
    if (
        any(
            batch[k] != frozen[k]
            for k in (
                "revision",
                "adapter_sha256",
                "adapter_config_sha256",
                "config_sha256",
            )
        )
        or batch["records_sha256"] != proto["records"]
        or proto["frozen"] != frozen["records_sha256"]
    ):
        raise ValueError("Different frozen evaluation or adapter")
    pred = [json.loads(x) for x in (root / "raw.jsonl").read_text().splitlines()]
    if [r["id"] for r in pred] != batch["ids"] or len(pred) != proto["n"]:
        raise ValueError("Incomplete predictions")
    return {r["id"]: r["text"] for r in pred}


def case(a, record, casekey, queries, pred, tmp):
    gid, block, rank = (record[k] for k in ("gid", "block", "rank"))
    folder = a.dataset.joinpath(*gid.split("__"))
    if a.cohort == "eight":
        prior = [
            r
            for r in table(a.reports / f"cap_profile_wide_{block}.csv")
            if r["method"] == "wide_linear" and int(r["rank"]) == rank
        ]
        a.fields = a.root / (
            "field_interior_replay"
            if block == "original"
            else "midpoint_replication/fields"
        )
        a.references = a.root / "references"
        outputs, _ = file_functions(a, gid)
        targets = [
            load_garmentcode(read(folder / (folder.name + "_specification.json"))),
            load_garmentcode(native_spec(gid, folder, None, multiplier=1.1)),
        ]

        @lru_cache(None)
        def grade(choice):
            if choice is None:
                return 0, 0
            return tuple(
                int(
                    measure(spec, target, 1)["cap_and_joins"]
                    and contour_bounds(load_garmentcode(spec), target)["within"]
                )
                for spec, target in zip(outputs(choice), targets, strict=True)
            )

        upper = 2.0
    else:
        prior = [
            r
            for r in table(a.reports / f"cap_profile_release_{block}.csv")
            if r["method"] == "both"
            and r["source"] == "geo_surface"
            and int(r["step"]) == 5
            and int(r["rank"]) == rank
        ]
        upper = 1.2
    (previous,) = prior
    truth = float(previous["truth"])
    if a.cohort == "natural":
        _, _, grade = released_task(gid, folder, truth, tmp, program_bounds=True)
    width = float(previous["choice"]) if previous["choice"] else None
    if grade(width) != (int(previous["repair"]), int(previous["edit"])):
        raise ValueError("Archived width-only result changed")
    roles = record["roles"]
    weights = [roles["received"][h]["torso_mm"] for h in ("f", "b")]
    if any(w <= 0 for w in weights):
        raise ValueError("Invalid received seam weights")
    for view in (
        ("received", "archived", "redraft") if pred is not None else ("archived",)
    ):
        key = f"{casekey}_{view}"
        text = (
            pred[key]
            if pred is not None
            else queries[key]["messages"][-1]["content"][0]["text"]
        )
        names, bounds = decode(text, roles[view], weights, upper)
        strict = bounds[0] if bounds and abs(bounds[0] - bounds[1]) < 1e-10 else None
        constrained = (
            min(max(width, bounds[0]), bounds[1])
            if width is not None and bounds
            else width
        )
        methods = [
            ("strict", strict),
            ("width_constrained", constrained),
            ("width", width),
            ("keep", 1.2),
        ]
        if pred is not None:
            measured = oriented_lengths(json.loads(queries[key]["geometry_text"]))
            lengths = [
                measured[tuple(e["sleeve"]), tuple(e["torso"])]
                for e in (roles[view]["f"], roles[view]["b"])
            ]
            if any(min(lengths_pair) <= 0 for lengths_pair in lengths):
                raise ValueError("Invalid cap lengths in the paired model input")
            direct = sum(
                w * s / t for (s, t), w in zip(lengths, weights, strict=True)
            ) / sum(weights)
            methods.append(("geometry_ratio", min(upper, max(1.0, direct))))
        for method, value in methods:
            repair, edit = grade(value)
            yield dict(
                block=block,
                rank=rank,
                camera=record["camera"],
                source=a.source,
                view=view,
                method=method,
                front_op=names[0],
                back_op=names[1],
                lo=bounds[0] if bounds else None,
                hi=bounds[1] if bounds else None,
                truth=truth,
                choice=value,
                repair=repair,
                edit=edit,
                joint=repair * edit,
            )


def run(a):
    proto = read(a.out / "protocol.json")
    path = a.out / "queries.jsonl"
    if digest(path) != proto["records"]:
        raise ValueError("Changed inputs")
    queries = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    pred = predictor(a, proto) if a.source == "model" else None
    if len(queries) != proto["n"] or (
        pred is not None and pred.keys() != queries.keys()
    ):
        raise ValueError("Unexpected record roster")
    rows = []
    for key, record in proto["cases"].items():
        with TemporaryDirectory(dir=a.out) as temp:
            rows.extend(case(a, record, key, queries, pred, Path(temp)))
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "reports", "out", "baseline", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--cohort", required=True, choices=("eight", "natural"))
    p.add_argument("--source", required=True, choices=("teacher", "model"))
    run(p.parse_args())
