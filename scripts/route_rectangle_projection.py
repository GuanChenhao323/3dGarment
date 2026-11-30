"""Choose a single- or four-corner editor from geometry and existing import checks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare_rectangle_projections import load
from repair_rectangular_panels import four_corners, is_rectangle, save_panel_marks
from test_seams_after_coordinate_repair import coordinate_first, manifests
from test_vertex_check_records import blocks, checks, coords
from sewable.gen.schema import text_to_pattern


def indicators(clean, damaged):
    source, raw = [
        text_to_pattern("{}", geometry_text=r["geometry_text"])[0]
        for r in (clean, damaged)
    ]
    mid, _, bits = coordinate_first(source, raw)
    groups = blocks(raw.panels, False)
    order, rest = divmod(bits, 10 * len(groups))
    if rest or order not in (0, 2, 3):
        raise ValueError("Unrecognized coordinate record")
    stored = [checks(coords(source, refs), order) for refs in groups] if order else []
    marks = save_panel_marks(json.loads(clean["geometry_text"]))
    return receipt_signals(mid, marks, groups, stored, order), bits, len(marks)


def receipt_signals(mid, marks, groups, stored, order):
    unresolved = sum(not np.array_equal(record, checks(coords(mid, refs), order))
                     for refs, record in zip(groups if order else [], stored, strict=True))
    failed = 0
    for n, marked in marks.items():
        if marked:
            p = mid.panels[n]
            seq = four_corners([e.kind for e in p.edges], p.endpoints)
            if seq is None:
                raise ValueError("Incompatible imported rectangle addresses")
            failed += int(not is_rectangle(p.vertices[seq]))
    parity = bool(order and unresolved == len(groups))
    shape = failed >= 2 and failed == sum(marks.values())
    return dict(checks=parity, rectangles=shape, either=parity or shape)


def run(root, study, single, four, out):
    cohort, a = load(single)
    cb, b = load(four)
    if cohort != cb:
        raise ValueError("Different evaluated cohorts")
    ids, _, paths = manifests(root, study, cohort)
    draws = np.random.default_rng(20261201).integers(len(ids), size=(2000, len(ids)))
    allrows = []
    with paths[0].open() as c, paths[1].open() as d:
        for rid, x, y in zip(ids, a, b, strict=True):
            cr, dr = json.loads(next(c)), json.loads(next(d))
            if (
                not rid == cr["id"] == dr["id"] == x["id"] == y["id"]
                or x["arms"]["stop"] != y["arms"]["stop"]
            ):
                raise ValueError("Different pattern or first stage")
            signals, bits, mark_bits = indicators(cr, dr)
            base = x["arms"]["stop"]
            if (bits, mark_bits) != (base["coordinate_bits"], base["rectangle_bits"]):
                raise ValueError(
                    "Routing evidence was not included in the stored budget"
                )
            routes = dict(single=False, four=True, **signals)
            allrows.append(
                {
                    k: dict((y if usefour else x)["arms"]["v2"], four=int(usefour))
                    for k, usefour in routes.items()
                }
            )
    points = np.array([r["single"]["points"] for r in allrows])
    with out.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cohort",
                "policy",
                "four_designs",
                "metric",
                "value",
                "minus_single",
                "lo95",
                "hi95",
                "minus_four",
                "lo95_four",
                "hi95_four",
            ]
        )
        for arm in allrows[0]:
            for key in (
                "recovered",
                "recovered_gathers",
                "lost",
                "lost_gathers",
                "abs_mm",
            ):
                vals = {
                    name: np.array([r[name][key] for r in allrows])
                    for name in (arm, "single", "four")
                }
                scale = points.sum() if key == "abs_mm" else 1
                deltas = []
                for ref in ("single", "four"):
                    delta = vals[arm] - vals[ref]
                    dist = delta[draws].sum(axis=1)
                    if key == "abs_mm":
                        dist /= points[draws].sum(axis=1)
                    deltas.extend(
                        [delta.sum() / scale, *np.percentile(dist, [2.5, 97.5])]
                    )
                w.writerow(
                    [
                        cohort,
                        arm,
                        sum(r[arm]["four"] for r in allrows),
                        "mae_mm" if key == "abs_mm" else key,
                        vals[arm].sum() / scale,
                        *deltas,
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "study", "single", "four", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.root, a.study, a.single, a.four, a.out)
