"""Measure incremental seam-guided repair after a fixed, geometry-only first stage."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_vertex_record_budget import choose
from compare_visible_repairs import pair, require_topology
from measure_secondary_gather_edit import decode
from repair_rectangular_panels import repair, residual, save_panel_marks
from score_repair_geometry import samples
from test_frozen_seam_memory import parsed, read_view, sha
from test_vertex_check_records import blocks, correct_imported_vertices

from sewable.gen.schema import text_to_pattern


def coordinate_mode(received):
    nblocks = len(blocks(received.panels, False))
    return choose(
        {
            "untouched": {"bits": 0, "stitches": len(received.stitches)},
            "global2": {"bits": 20 * nblocks},
            "global3": {"bits": 30 * nblocks},
        }
    )


def coordinate_first(source, received):
    out, changed, bits, _ = correct_imported_vertices(source, received, coordinate_mode(received))
    return out, changed, bits


def outcomes(pattern, labels, keys):
    return {
        k: (ops[0], residual(pattern, ops[0]) > 3)
        for k, ops in labels.items()
        if k in keys and len(ops) == 1
    }


def assess(cr, dr, pred, allocation=False, editor=repair, collect=None, other_editors=None, other_relations=None):
    truth = cr["messages"][-1]
    if truth != dr["messages"][-1]:
        raise ValueError("Unmatched declarations")
    program = truth["content"][0]["text"]
    native, graph = decode(program, cr["geometry_text"])
    source = text_to_pattern("{}", geometry_text=cr["geometry_text"])[0]
    raw = text_to_pattern("{}", geometry_text=dr["geometry_text"])[0]
    require_topology(native, source)
    require_topology(source, raw)
    if (
        raw.meta["rejected"]
        or source.meta["rejected"]
        or any(source.panels[n].endpoints != p.endpoints for n, p in raw.panels.items())
    ):
        raise ValueError("Nonmatching coordinate addresses")
    mid, changed, bits = coordinate_first(source, raw)
    marks = save_panel_marks(json.loads(cr["geometry_text"]))
    keys = {pair(st.a, st.b) for st in raw.stitches}
    labels = relations(program)
    types = {k: ops[0][0] for k, ops in labels.items() if len(ops) == 1}
    eq = {k for k, t in types.items() if t == "seam_equal"}
    gathers = {k for k, t in types.items() if t == "gather"}
    equal = {k: [["seam_equal", *k]] for k in keys}
    predicted = text_to_pattern(pred["text"], geometry_text=dr["geometry_text"])[0]
    same = not predicted.meta["rejected"]
    if same:
        try:
            require_topology(raw, predicted)
        except ValueError:
            same = False
        else:
            same = np.allclose(samples(predicted), samples(raw), rtol=0, atol=1e-6)
    detectors = {
        "equal": outcomes(mid, equal, keys),
        "v2": outcomes(mid, parsed(pred), keys) if same else {},
        "declared": outcomes(mid, labels, keys),
    }
    for name in other_editors or {}:
        detectors[name] = detectors[(other_relations or {}).get(name, "v2")]
    extra_cost = {}
    if allocation:
        from budget_seam_ratios import (
            decode as read_ratios,
        )
        from budget_seam_ratios import (
            encode as store_ratios,
        )
        from budget_seam_ratios import (
            refine,
        )
        from infer_shared_construction_factors import oriented_lengths

        remaining = 3 * len(raw.stitches) - bits
        sizes = oriented_lengths(json.loads(cr["geometry_text"]))
        import_keys = {pair(s.a, s.b) for s in source.stitches}
        if import_keys != keys:
            raise ValueError("Different import and receipt addresses")
        for allocation_rule in ("fixed", "adaptive", "all"):
            packet, cost = store_ratios(
                sizes, import_keys, marks, remaining, allocation_rule
            )
            if packet.bit_length() > cost or (
                allocation_rule != "all" and cost > remaining
            ):
                raise ValueError("Unaccounted import bits")
            records = read_ratios(keys, marks, remaining, allocation_rule, packet)
            for geometry in (False, True):
                arm = allocation_rule + ("_geometry" if geometry else "_model")
                assigned = refine(mid, keys, parsed(pred), records, geometry)
                detectors[arm] = (
                    outcomes(mid, assigned, keys) if same or geometry else {}
                )
                extra_cost[arm] = cost
    clean = valid_seams(native, graph)[0]
    start = valid_seams(raw, graph)[0]
    first = valid_seams(mid, graph)[0] if changed else start
    ref = samples(native)
    rows = {}
    trace = {}
    for arm in ("stop", "shape", *detectors):
        dec = detectors.get(arm, {})
        apply_editor = (other_editors or {}).get(arm, editor)
        final, moves = (
            (mid, [])
            if arm == "stop"
            else apply_editor(mid, dec, marks, shape_only=arm == "shape")
        )
        if collect is not None:
            collect[arm] = final
        passed = valid_seams(final, graph)[0] if moves else first
        recovered = (clean - start) & passed
        lost = (clean & start) - passed
        new = (clean - first) & passed
        harmed = (clean & first) - passed
        flagged = {k for k, (_, flag) in dec.items() if flag}
        untouched_gathers = clean & first & gathers
        broken_equal = (clean - first) & eq
        err = np.linalg.norm(samples(final) - ref, axis=1)
        rows[arm] = {
            "garments": 1,
            "coordinate_bits": bits,
            "rectangle_bits": len(marks),
            "model_usable": int(same),
            "broken": len(clean - start),
            "remaining": len(clean - first),
            "recovered": len(recovered),
            "recovered_gathers": len(recovered & gathers),
            "lost": len(lost),
            "lost_gathers": len(lost & gathers),
            "second_restored": len(new),
            "second_restored_gathers": len(new & gathers),
            "second_harmed": len(harmed),
            "reversed_first_stage": len(harmed - start),
            "harmed_originally_intact": len(harmed & start),
            "second_harmed_gathers": len(harmed & gathers),
            "moves": len(moves),
            "intact_gathers": len(untouched_gathers),
            "residual_broken_equal": len(broken_equal),
            "flagged_intact_gathers": len(untouched_gathers & flagged)
            if arm in detectors
            else None,
            "flagged_intact_gathers_called_equal": sum(
                dec[k][0][0] == "seam_equal" for k in untouched_gathers & flagged
            )
            if arm in detectors
            else None,
            "missed_residual_equal": len(broken_equal - flagged)
            if arm in detectors
            else None,
            "missed_residual_equal_called_gather": sum(
                k in dec and dec[k][0][0] == "gather" for k in broken_equal - flagged
            )
            if arm in detectors
            else None,
            "points": len(err),
            "abs_mm": float(err.sum()),
        }
        trace[arm] = {"restored": sorted(new), "harmed": sorted(harmed)}
        if allocation:
            rows[arm]["ratio_bits"] = extra_cost.get(arm, 0)
    return rows, trace


def manifests(root, fresh, cohort):
    if cohort in ("fresh", "fresh-broad"):
        view = "broad" if cohort == "fresh-broad" else "sparse"
        reg = json.loads((fresh / "protocol.json").read_text())
        current, preds = read_view(fresh / ("pred_" + view), 128)
        paths = [fresh / "clean.jsonl", fresh / (view + ".jsonl")]
        if any(sha(p) != reg["subsets"][p.stem] for p in paths) or (
            current["ids"],
            current["revision"],
            current["config_sha256"],
            current["adapter_sha256"],
        ) != (reg["ids"], reg["revision"], reg["config"], reg["adapter"]):
            raise ValueError("Different fresh replication")
    else:
        independent = cohort == "replication"
        base = root / "paired_replication128" if independent else root
        a, b = (
            ("pred_clean", "pred_sparse")
            if independent
            else ("clean", "pert" if cohort == "broad" else "sparse")
        )
        cm, _ = read_view(base / a, 128 if independent else 500)
        current, preds = read_view(base / b, 128 if independent else 500)
        if any(
            cm[k] != current[k]
            for k in ("ids", "revision", "config_sha256", "adapter_sha256")
        ):
            raise ValueError("Different archived views")
        paths = [Path(m["records"]) for m in (cm, current)]
        if any(
            sha(p) != m["records_sha256"]
            for p, m in zip(paths, (cm, current), strict=True)
        ):
            raise ValueError("Different archived inputs")
    return current["ids"], preds, paths


def run(root, fresh, out, cohort, allocation=False, editor=repair, other_editors=None, other_relations=None):
    ids, preds, paths = manifests(root, fresh, cohort)
    out.mkdir(exist_ok=False, parents=True)
    allrows = []
    seen = set()
    with (
        paths[0].open() as c,
        paths[1].open() as d,
        (out / "cases.jsonl").open("x", buffering=1) as f,
    ):
        for rid, pred in zip(ids, preds, strict=True):
            cr, dr = json.loads(next(c)), json.loads(next(d))
            if (
                cr["id"] != rid
                or dr["id"] != rid
                or cr["design_id"] != dr["design_id"]
                or cr["design_id"] in seen
            ):
                raise ValueError("Design mismatch or overlap")
            seen.add(cr["design_id"])
            rows, trace = assess(cr, dr, pred, allocation, editor, other_editors=other_editors,
                                 other_relations=other_relations)
            f.write(
                json.dumps({"id": rid, "arms": rows, "stage_two_changes": trace}) + "\n"
            )
            allrows.append(rows)
    with (out / "aggregate.csv").open("x", newline="") as f:
        writer = None
        for arm in allrows[0]:
            total = Counter()
            for row in allrows:
                total.update({k: v for k, v in row[arm].items() if v is not None})
            report = {
                "cohort": cohort,
                "arm": arm,
                **{
                    k: total[k] if allrows[0][arm][k] is not None else ""
                    for k in allrows[0][arm]
                },
                "mae_mm": total["abs_mm"] / total["points"],
            }
            if writer is None:
                writer = csv.DictWriter(f, list(report))
                writer.writeheader()
            writer.writerow(report)
    rng = np.random.default_rng(20261201)
    draws = rng.integers(len(ids), size=(2000, len(ids)))
    with (out / "paired.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["cohort", "comparator", "metric", "v2_minus_comparator", "lo95", "hi95"]
        )
        for other in (
            (
                "fixed_model",
                "adaptive_model",
                "fixed_geometry",
                "adaptive_geometry",
                "all_model",
                "all_geometry",
            )
            if allocation
            else ("stop", "shape", "equal", "declared", *(other_editors or {}))
        ):
            for metric in ("recovered", "recovered_gathers", "lost", "abs_mm"):
                delta = np.array([r["v2"][metric] - r[other][metric] for r in allrows])
                boot = delta[draws].sum(axis=1)
                val = delta.sum()
                if metric == "abs_mm":
                    points = np.array([r["stop"]["points"] for r in allrows])
                    val /= points.sum()
                    boot /= points[draws].sum(axis=1)
                writer.writerow(
                    [
                        cohort,
                        other,
                        "mae_mm" if metric == "abs_mm" else metric,
                        val,
                        *np.percentile(boot, [2.5, 97.5]),
                    ]
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=["replication", "original", "broad", "fresh", "fresh-broad"])
    for arg in ("root", "fresh", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--allocation", action="store_true")
    cli.add_argument("--project-rectangle", action="store_true")
    a = cli.parse_args()
    if a.project_rectangle:
        from project_marked_rectangle import project_panels

        editor = project_panels
    else:
        editor = repair
    run(a.root, a.fresh, a.out, a.cohort, a.allocation, editor)
