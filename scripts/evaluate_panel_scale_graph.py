"""Compare graph choices on the same free-form panels without access to source coordinates."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair, require_topology
from localize_sleeve_damage import digest
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from score_repair_geometry import samples
from seam_preflight import compare_flags
from solve_local_seam_graph import solve_local
from solve_panel_scale_graph import solve_scales
from test_frozen_seam_memory import parsed, read_view
from test_seams_after_coordinate_repair import manifests

from sewable.gen.schema import text_to_pattern


def assess(clean, damaged, prediction, trace, rank, solver, clean_prediction=None):
    if clean["messages"][-1] != damaged["messages"][-1]:
        raise ValueError("Different source declarations")
    truth = clean["messages"][-1]["content"][0]["text"]
    reference, graph = decode(truth, clean["geometry_text"])
    received = text_to_pattern("{}", geometry_text=damaged["geometry_text"])[0]
    require_topology(reference, received)
    if received.meta["rejected"]:
        raise ValueError("Invalid received pattern")
    keys = sorted({pair(st.a, st.b) for st in received.stitches})
    oracle = relations(truth)
    model = parsed(prediction)
    clean_ok = valid_seams(reference, graph)[0]
    before, initial_valid = valid_seams(received, graph)
    enrolled = {
        k: oracle[k][0][0]
        for k in keys
        if k in clean_ok and len(oracle.get(k, ())) == 1
    }
    predicted = [model[k][0] for k in keys if len(model.get(k, ())) == 1]
    raw = samples(received)
    original = samples(reference)
    intact = np.linalg.norm(raw - original, axis=1) < 1e-6
    arms = {
        "input": [],
        "equal": [["seam_equal", *k] for k in keys],
        "exempt": [op for op in predicted if op[0] == "seam_equal"],
        "predicted": predicted,
        "declared": [oracle[k][0] for k in keys if len(oracle.get(k, ())) == 1],
    }
    if clean_prediction is not None:
        source = text_to_pattern("{}", geometry_text=clean["geometry_text"])[0]
        arms = compare_flags(source, received, keys, predicted, clean_prediction)
    elif solver is solve_local:
        arms["unguarded"] = predicted
    for method, ops in arms.items():
        if method == "unguarded":
            out = solve_local(received, ops, guard=False)
        else:
            out = solver(received, ops) if ops else received
        passed, valid = valid_seams(out, graph) if ops else (before, initial_valid)
        coords = samples(out)
        errors = np.linalg.norm(coords - original, axis=1)
        motion = np.linalg.norm(coords - raw, axis=1)
        if not np.isfinite(errors).all() or motion.max() > 10.0001:
            raise ValueError("Nonfinite error or movement beyond cap")
        row = {
            "rank": rank,
            "method": method,
            "relations": len(ops),
            "valid": int(valid),
            "points": len(raw),
            "sum_error_mm": errors.sum(),
            "max_move_mm": motion.max(),
            "intact_points": intact.sum(),
            "intact_moved_over_1mm": int((intact & (motion > 1)).sum()),
        }
        if clean_prediction is not None:
            coded = method in ("clean_model", "clean_ruler")
            row["bits"] = len(keys) if coded else 0
            row["bytes"] = (len(keys) + 7) // 8 if coded else 0
        for kind in ("seam_equal", "ease", "gather"):
            group = {k for k, t in enrolled.items() if t == kind}
            row.update(
                {
                    kind + "_broken": len(group - before),
                    kind + "_intact": len(group & before),
                    kind + "_rescued": len((group - before) & passed),
                    kind + "_lost": len((group & before) - passed),
                }
            )
        trace.write(
            json.dumps(
                {
                    "rank": rank,
                    "method": method,
                    "restored": sorted((enrolled.keys() - before) & passed),
                    "lost": sorted((enrolled.keys() & before) - passed),
                }
            )
            + "\n"
        )
        yield row


def run(a):
    if a.preflight and not a.local:
        raise ValueError("--preflight requires --local")
    solver = solve_local if a.local else solve_scales
    path = "solve_local_seam_graph.py" if a.local else "solve_panel_scale_graph.py"
    ids, preds, paths = manifests(a.root, None, a.cohort)
    priors = [None] * len(ids)
    provenance = {}
    if a.preflight:
        folder = a.root / (
            "paired_replication128/pred_clean" if a.cohort == "replication" else "clean"
        )
        meta, priors = read_view(folder, len(ids))
        if meta["ids"] != ids or Path(meta["records"]) != paths[0]:
            raise ValueError("Clean predictions are not paired")
        provenance = {
            "preflight": digest(Path(__file__).with_name("seam_preflight.py")),
            "prior": digest(folder / "raw.jsonl"),
        }
    count = len(ids) if a.limit is None else a.limit
    if not 1 <= count <= len(ids):
        raise ValueError("Invalid pilot size")
    a.out.mkdir(parents=True, exist_ok=False)
    record_json(
        a.out / "protocol.json",
        {
            **provenance,
            "cohort": a.cohort,
            "n": count,
            "code": digest(Path(__file__)),
            "solver": digest(Path(__file__).with_name(path)),
            "inputs": [digest(p) for p in paths],
        },
    )
    seen = set()
    with (
        paths[0].open() as clean,
        paths[1].open() as damaged,
        (a.out / "trace.jsonl").open("x") as trace,
        (a.out / "scores.csv").open("x", newline="", buffering=1) as f,
    ):
        writer = None
        for rank, (rid, pred) in enumerate(zip(ids, preds, strict=True), 1):
            if rank > count:
                break
            cr, dr = json.loads(next(clean)), json.loads(next(damaged))
            if (
                cr["id"] != rid
                or dr["id"] != rid
                or cr["design_id"] != dr["design_id"]
                or cr["design_id"] in seen
            ):
                raise ValueError("Mismatched enrollment")
            seen.add(cr["design_id"])
            for row in assess(cr, dr, pred, trace, rank, solver, priors[rank - 1]):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    if len(seen) != count:
        raise ValueError("Incomplete enrollment")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["broad", "original", "replication"])
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())
