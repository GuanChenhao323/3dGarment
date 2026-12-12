"""Contrast exact addresses and geometric transfer on a known validation sewing graph."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from compare_visible_repairs import pair
from given_incidence import strip
from predict_stitch_program import digest, read, record_json
from score_stitch_program import matched_ops, parse_output, reference
from seam_reach import impossible
from solve_local_seam_graph import residual, solve_local
from stitch_topology import decoded
from summarize_visual_archive import rows
from summarize_visual_mates import write

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

PLANS = ("raw", "equal", "visual_geometry", "visual_program", "declared", "transferred")
COUNTS = (
    "blocked",
    "ceiling",
    "pass_all",
    "over",
    "fixed",
    "harmed",
    "blocked_after",
    "passed_transfer",
    "solver_failed",
    "moved",
)
COMMON = (
    "n_gt",
    "valid",
    "ref_over",
    "ref_pass",
    "matched",
    "complete",
    "same_label",
    "transfer_ceiling",
    "transfer_blocked",
    "blocked_on_clean",
    "ref_blocked",
    "blocked_gather",
    "blocked_ease",
    "blocked_equal",
)


def key(op):
    return pair(*op[1:3])


def label(op):
    return (op[0],) if op[0] == "seam_equal" else (op[0], tuple(op[1]), op[3])


def bad(p, ops):
    return {j for j, op in enumerate(ops) if residual(p, op) > 3}


def evaluate(i, source, rules, codes, ref, novel):
    gt, graph = reference(ref)
    g = json.loads(ref["geometry_text"])
    g["stitches"] = [s[:3] for s in g["stitches"]]
    truth = sorted(expand(g, codes), key=key)
    ref_bad = bad(gt, truth)
    meta = {
        "rank": i,
        "unseen": novel,
        **dict.fromkeys(COMMON, 0),
        "n_gt": len(truth),
        "ref_over": len(ref_bad),
        "ref_pass": int(not ref_bad),
        "iou": 0.0,
        "f1": 0.0,
    }
    stats = {m: dict.fromkeys(COUNTS, 0) for m in PLANS}
    trace = {"ref_bad": sorted(ref_bad)}
    if source["status"] != "ok":
        return meta, stats, trace
    geom = source["geometry"]
    p = parse_output(compact(geom), "geometry")[0]
    if strip(g) != strip(geom) or decoded(p) != decoded(gt):
        raise ValueError("Privileged incidence changed")
    # Inference arms have no access to either correspondence map.
    proposals = {"raw": [], "equal": [["seam_equal", *key(t)] for t in truth]}
    for m in ("visual_geometry", "visual_program"):
        _, pred, err = parse_output(compact({**geom, "relations": rules[m]}), "program")
        if err or [key(x) for x in pred] != [key(x) for x in truth]:
            raise ValueError("Invalid predicted program")
        proposals[m] = pred
    matching = panel_iou_cd(p, gt)
    f = stitch_f1(p, gt, matching=matching)
    grade, info = intent_transfer(p, gt, graph, matching=matching)
    alt = matched_ops(grade)
    if info["n_declared"] or len(alt) != info["n_gt_match"] or len(alt) > f["tp"]:
        raise ValueError("Wrong grading source")
    proposals.update(declared=truth, transferred=alt)
    lookup = {key(x): label(x) for x in truth}
    same = sum(lookup[key(x)] == label(x) for x in alt)
    if len(lookup) != len(truth) or not truth:
        raise ValueError("Reference not bijective")
    direct = bad(p, truth)
    locked = impossible(p, truth)
    alt_locked = impossible(p, alt)
    complete = len(alt) == len(truth)
    meta.update(
        valid=1,
        matched=len(alt),
        complete=int(complete),
        same_label=same,
        transfer_ceiling=int(complete and not alt_locked),
        transfer_blocked=len(alt_locked),
        blocked_on_clean=len(locked - ref_bad),
        ref_blocked=len(locked & ref_bad),
        iou=matching["iou_mean"],
        f1=f["f1"],
    )
    for k, name in (("gather", "gather"), ("ease", "ease"), ("equal", "seam_equal")):
        meta["blocked_" + k] = sum(truth[j][0] == name for j in locked)
    trace.update(
        locked=sorted(locked),
        alt_locked=sorted(alt_locked),
        direct=sorted(direct),
        declarations=truth,
        transferred=alt,
    )
    for m, ops in proposals.items():
        row = stats[m]
        row.update(ceiling=int(not locked), blocked=len(locked))
        try:
            q = solve_local(p, ops) if ops else p
        except (
            ArithmeticError,
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as exc:
            row["solver_failed"] = 1
            trace[m + "_error"] = str(exc)
            continue
        motion = max(
            float(np.abs(q.panels[k].vertices - v.vertices).sum(1).max())
            for k, v in p.panels.items()
        )
        failed = bad(q, truth)
        other = bad(q, alt)
        if (
            motion > 10.00001
            or decoded(q) != decoded(p)
            or not locked <= failed
            or not alt_locked <= other
        ):
            raise ValueError("Budget, bound or structure changed")
        row.update(
            pass_all=int(not failed),
            over=len(failed),
            fixed=len(direct - failed),
            harmed=len(failed - direct),
            blocked_after=len(failed & locked),
            passed_transfer=int(complete and not other),
            moved=int(motion > 1e-7),
        )
        trace[m + "_result"] = {
            "bad": sorted(failed),
            "alt_bad": sorted(other),
            "vertices": {
                k: v.vertices.tolist()
                for k, v in q.panels.items()
                if not np.array_equal(v.vertices, p.panels[k].vertices)
            },
        }
    return meta, stats, trace


def run(paired, refs, structure, study, out, pilot):
    cfg = read(paired / "paired.json")
    path = paired / "program.val.jsonl"
    g = study / "given"
    drawing = study / "draw"
    head = study / "rules"
    source = read(g / "protocol.json")
    d = read(drawing / "protocol.json")
    h = read(head / "protocol.json")
    if (
        cfg["smoke"]
        or digest(refs) != cfg["val"]["source_sha256"]
        or digest(path) != cfg["val"]["program"]["sha256"]
        or source["source"] != cfg["val"]["geometry"]["sha256"]
        or source["privileged"] != "named_sizes_pairs_flip"
        or d["graphs"] != digest(g / "protocol.json")
        or d["method"] != "given"
        or d["predictions"] != digest(drawing / "predictions.json")
        or h["drawing"] != digest(drawing / "protocol.json")
        or h["rules"] != digest(head / "rules.json")
        or read(structure / "protocol.json")["rows"] != digest(structure / "rows.csv")
    ):
        raise ValueError("Wrong protocol")
    audit = [x for x in rows(structure / "rows.csv") if x["method"] == "joint"]
    case = list(records(path))
    wanted = {x["garment_id"] for x in case}
    truth = {r["garment_id"]: r for r in records(refs) if r["garment_id"] in wanted}
    if len(truth) != 500 or len(case) != 500:
        raise ValueError("Missing reference")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": digest(paired / "paired.json"),
            "rules": digest(head / "protocol.json"),
            "audit": digest(structure / "rows.csv"),
            "solver": digest(Path(__file__).with_name("solve_local_seam_graph.py")),
        },
    )
    given = read(g / "graphs.json")
    table = []
    for i, (r, design, proposal, a) in enumerate(
        zip(
            case,
            read(drawing / "predictions.json"),
            read(head / "rules.json"),
            audit,
            strict=True,
        ),
        1,
    ):
        if pilot and i > 8:
            break
        ref = truth[r["garment_id"]]
        if (
            ref["split"] != "val"
            or any(ref[k] != r[k] for k in ("images", "split", "design_id"))
            or i != design["rank"]
            or i != proposal["rank"]
            or i != int(a["rank"])
        ):
            raise ValueError("Changed ranks")
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            labels = json.loads(target_of(r))
            if strip(labels) != given[i - 1]["given"]:
                raise ValueError("Wrong supplied graph")
            meta, stats, trace = evaluate(
                i, design, proposal, labels["relations"], ref, int(a["unseen"])
            )
            record_json(path, {"meta": meta, "stats": stats, "trace": trace})
        result = read(path)
        if result["meta"]["rank"] != i or result["meta"]["n_gt"] != int(a["target"]):
            raise ValueError("Wrong reference seam count")
        table.extend(
            {**result["meta"], "method": m, **result["stats"][m]} for m in PLANS
        )
        if i % 20 == 0:
            print(i, flush=True)
    write(out / ("pilot.csv" if pilot else "cases.csv"), table)
    print("complete", len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "structure", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
