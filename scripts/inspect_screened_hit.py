"""Inspect selected unseen exact graphs and distinguish lost repairs from newly damaged seams."""

import argparse
from pathlib import Path

import numpy as np
from audit_program_use import compare
from compare_visible_repairs import pair
from guard_cut_geometry import SCALES, failures, groups, guarded
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from solve_local_seam_graph import endpoint_step, residual, solve_local
from trace_rule_switch import compare as switches

from sewable.gen.stitch_program import compact


def scale(p, q, step):
    for factor in SCALES:
        if all(
            np.allclose(
                q.panels[k].vertices[j],
                v + factor * step.get((k, j), 0.0),
                rtol=0,
                atol=1e-10,
            )
            for k, panel in p.panels.items()
            for j, v in enumerate(panel.vertices)
        ):
            return factor
    raise ValueError("Different step")


def inspect(r, case):
    scores = case["result"]
    trace = case["trace"]["trace"]
    p, ops, _ = parse_output(
        compact({**r["draw"]["geometry"], "relations": r["rules"]["visual_program"]}),
        "program",
    )
    eq = [["seam_equal", *k] for k in sorted(pair(*op[1:3]) for op in ops)]
    info = compare(
        ops, trace["oracle"], scores["equal"], scores["visual_program"], trace
    )
    print(
        "matched, reference non-equalities, predicted gathers, unmatched non-equalities",
        info["matched"],
        info["ref_non_equal"],
        info["gather"],
        info["unmatched_non_equal"],
    )
    print(
        "lost repairs, new damage",
        *[
            sum(v[2] == tag for v in switches(trace, ops))
            for tag in ("lost_repair", "new_damage")
        ],
    )
    for name, plan in (("equal", eq), ("visual_program", ops)):
        step = endpoint_step(p, plan)
        q = solve_local(p, plan)
        if (
            sorted(i for i, op in enumerate(trace["oracle"]) if residual(q, op) > 3)
            != trace[name]["bad"]
        ):
            raise ValueError("Replay failed")
        alt, _levels = guarded(p, plan, True, step=step)
        blocks = len(groups(p, plan, step, True)[0])
        print(
            name,
            "scale, blocks, original over, local over, local cut issues",
            scale(p, q, step),
            blocks,
            scores[name]["over"],
            sum(residual(alt, op) > 3 for op in trace["oracle"]),
            len(failures(alt)),
        )
    for method in ("raw", "equal", "visual_program", "declared"):
        print(
            method,
            "n_gt n_pred iou_ppm f1_ppm over t2 stable_cut",
            *[
                scores[method][k]
                for k in (
                    "n_gt",
                    "n_pred",
                    "iou_ppm",
                    "f1_ppm",
                    "over",
                    "t2",
                    "stable_cut",
                )
            ],
        )


def run(pred, grade, score):
    if read(score / "protocol.json")["source"] != digest(
        grade / "protocol.json"
    ) or read(grade / "protocol.json")["pred"] != digest(pred / "done.json"):
        raise ValueError("Mismatched scores")
    files = read(pred / "done.json")["files"]
    if len(files) != 500:
        raise ValueError("Incomplete study")
    hits = 0
    for name, h in sorted(files.items()):
        a = read(grade / name)
        if not a["unseen"] or not a["mixed"]["exact"]:
            continue
        if h != digest(pred / name):
            raise ValueError("Changed proposal")
        c = read(score / name)
        if c["rank"] != a["rank"] or not c["unseen"] or not c["result"]["raw"]["exact"]:
            raise ValueError("Mismatch in exact subset")
        inspect(read(pred / name)["mixed"], c)
        hits += 1
    print("unseen exact matches inspected", hits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "grade", "score"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
