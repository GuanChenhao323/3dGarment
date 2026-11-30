"""Measure how much archived CAD damage plain coordinate checks can reverse."""

import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import require_topology
from measure_secondary_gather_edit import decode
from score_repair_geometry import samples
from test_frozen_seam_memory import sha

from sewable.gen.schema import text_to_pattern

PRIME = 31


def blocks(panels, per_panel):
    by_panel = [
        [(name, i) for i in range(len(panels[name].vertices))]
        for name in sorted(panels)
    ]
    sequences = (
        by_panel if per_panel else [list(itertools.chain.from_iterable(by_panel))]
    )
    return [
        seq[i : i + PRIME - 1]
        for seq in sequences
        for i in range(0, len(seq), PRIME - 1)
    ]


def coords(pattern, refs):
    xy = np.array([pattern.panels[n].vertices[i] for n, i in refs])
    if not np.array_equal(xy, xy.astype(np.int64)):
        raise ValueError("Expected the integer-millimetre archived coordinates")
    return xy.astype(np.int64)


def checks(xy, order):
    positions = np.arange(1, len(xy) + 1, dtype=np.int64)
    return np.array([(positions**k @ xy) % PRIME for k in range(order)])


def recover(xy, record):
    diff = (record - checks(xy, len(record))) % PRIME
    if not np.any(diff[0]):
        return xy
    indices = np.arange(1, len(xy) + 1)
    for axis in range(2):
        for k in range(1, len(diff)):
            indices = indices[(indices**k * diff[0, axis]) % PRIME == diff[k, axis]]
    if len(indices) != 1:
        return xy
    signed = (diff[0] + PRIME // 2) % PRIME - PRIME // 2
    target = xy.copy()
    target[indices[0] - 1] += signed
    return target


def apply(received, stored, groups, order):
    out = received.copy()
    changed = set()
    for refs, record in zip(groups, stored, strict=True):
        xy = coords(received, refs)
        final = recover(xy, record) if order else record
        for row in np.flatnonzero((xy != final).any(axis=1)):
            name, i = refs[row]
            out.panels[name].vertices[i] = final[row]
            changed.add((name, i))
    for name in {n for n, _ in changed}:
        out.panels[name].sync_edges()
    return out, changed


def correct_imported_vertices(clean_geometry, received, mode):
    groups = blocks(received.panels, mode.startswith("panel"))
    nverts = sum(map(len, groups))
    if mode == "untouched":
        target, changed, bits = received, set(), 0
    else:
        order = 0 if mode == "full_vertices" else int(mode[-1])
        stored = [
            checks(coords(clean_geometry, refs), order)
            if order
            else coords(clean_geometry, refs)
            for refs in groups
        ]
        target, changed = apply(received, stored, groups, order)
        bits = 10 * order * len(groups) if order else 64 * nverts
    return target, changed, bits, nverts


def score(cr, dr):
    if cr["messages"][-1] != dr["messages"][-1]:
        raise ValueError("Different evaluation declarations")
    truth = cr["messages"][-1]["content"][0]["text"]
    source, graph = decode(truth, cr["geometry_text"])
    received = text_to_pattern("{}", geometry_text=dr["geometry_text"])[0]
    clean_geometry = text_to_pattern("{}", geometry_text=cr["geometry_text"])[0]
    if received.meta["rejected"] or clean_geometry.meta["rejected"]:
        raise ValueError("Geometry-only import failed")
    require_topology(source, received)
    for name, p in source.panels.items():
        if p.endpoints != received.panels[name].endpoints:
            raise ValueError("Changed vertex and edge addresses")
    pristine = samples(source)
    cv, rv = valid_seams(source, graph)[0], valid_seams(received, graph)[0]
    gathers = {
        k
        for k, ops in relations(truth).items()
        if len(ops) == 1 and ops[0][0] == "gather"
    }
    for mode in [
        "untouched",
        "global2",
        "global3",
        "panel2",
        "panel3",
        "full_vertices",
    ]:
        target, changed, bits, nverts = correct_imported_vertices(
            clean_geometry, received, mode
        )
        passed = valid_seams(target, graph)[0] if changed else rv
        recovered, lost = (cv - rv) & passed, (cv & rv) - passed
        clean_moves = sum(
            np.array_equal(source.panels[n].vertices[i], received.panels[n].vertices[i])
            for n, i in changed
        )
        error = np.linalg.norm(pristine - samples(target), axis=1)
        yield (
            mode,
            Counter(
                garments=1,
                bits=bits,
                vertices=nverts,
                stitches=len(received.stitches),
                broken=len(cv - rv),
                broken_gathers=len((cv - rv) & gathers),
                recovered=len(recovered),
                recovered_gathers=len(recovered & gathers),
                lost=len(lost),
                lost_gathers=len(lost & gathers),
                moved=len(changed),
                clean_moves=clean_moves,
                points=len(error),
                abs_mm=error.sum(),
                exact=int(error.max() < 1e-6),
            ),
        )


def main(root, fresh, out, limit):
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    totals = {}
    for cohort, size in [("original", 500), ("replication", 128), ("fresh", 128)]:
        if cohort == "fresh":
            meta = json.loads((fresh / "protocol.json").read_text())
            ids = meta["ids"]
            paths = [fresh / (view + ".jsonl") for view in ["clean", "sparse"]]
            if any(sha(p) != meta["subsets"][p.stem] for p in paths):
                raise ValueError("Changed independent selection")
        else:
            dirs = (
                [root / x for x in ("clean", "sparse")]
                if cohort == "original"
                else [
                    root / "paired_replication128" / ("pred_" + x)
                    for x in ("clean", "sparse")
                ]
            )
            metas = [
                json.loads((folder / "batch_protocol.json").read_text())
                for folder in dirs
            ]
            ids = metas[0]["ids"]
            if ids != metas[1]["ids"]:
                raise ValueError("Different cohort manifests")
            paths = [Path(m["records"]) for m in metas]
            if any(
                sha(p) != m["records_sha256"] for p, m in zip(paths, metas, strict=True)
            ):
                raise ValueError("Changed archived inputs")
        if len(ids) != size:
            raise ValueError("Different cohort size")
        with (
            paths[0].open() as clean,
            paths[1].open() as damaged,
            (out / (cohort + ".jsonl")).open("x") as f,
        ):
            for rid in ids[:limit]:
                cr, dr = json.loads(next(clean)), json.loads(next(damaged))
                design = cr["design_id"]
                if (
                    cr["id"] != rid
                    or dr["id"] != rid
                    or dr["design_id"] != design
                    or design in seen
                ):
                    raise ValueError("Pair ordering or design overlap")
                seen.add(design)
                rows = dict(score(cr, dr))
                f.write(
                    json.dumps({"id": rid, "arms": rows}, default=lambda v: v.item())
                    + "\n"
                )
                for arm, values in rows.items():
                    totals.setdefault((cohort, arm), Counter()).update(values)
        print(cohort, min(size, limit), flush=True)
    with (out / "aggregate.csv").open("x", newline="") as f:
        writer = None
        for (cohort, arm), total in totals.items():
            row = dict(
                cohort=cohort,
                arm=arm,
                **total,
                mae_mm=total["abs_mm"] / total["points"],
                bits_per_design=total["bits"] / total["garments"],
            )
            if writer is None:
                writer = csv.DictWriter(f, list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "fresh", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--limit", type=int, default=500)
    a = parser.parse_args()
    main(a.root, a.fresh, a.out, a.limit)
