"""Score geometry changes against correspondences frozen on the common image-only draft."""

import argparse
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from compare_visible_repairs import pair
from couple_image_drawings import ARMS
from generate_coupled_panels import programs
from predict_stitch_program import digest, read, record_json
from score_given_incidence import bad, key
from score_stitch_program import ERRORS, checked, matched_ops, parse_output, reference
from seam_reach import impossible
from solve_local_seam_graph import solve_local
from stitch_topology import decoded
from summarize_visual_mates import write

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact


def cohort(paired, refs):
    cfg = read(paired / "paired.json")
    source = paired / "geometry.val.jsonl"
    if (
        digest(refs) != cfg["val"]["source_sha256"]
        or digest(source) != cfg["val"]["geometry"]["sha256"]
    ):
        raise ValueError("Wrong validation inputs")
    cases = list(records(source))
    ids = {r["garment_id"] for r in cases}
    lookup = {}
    for r in records(refs):
        k = r["garment_id"]
        if k in ids:
            if k in lookup:
                raise ValueError("Duplicate reference")
            lookup[k] = r
    if len(lookup) != len(cases) or len(cases) != 500:
        raise ValueError("Incorrect validation size")
    result = []
    for r in cases:
        ref = lookup[r["garment_id"]]
        if ref["split"] != "val" or any(
            r[k] != ref[k] for k in ("images", "design_id", "split")
        ):
            raise ValueError("Wrong reference")
        result.append(ref)
    return result


def displacement(p, q):
    if decoded(p) != decoded(q):
        raise ValueError("Changed connectivity")
    return max(
        float(abs(q.panels[k].vertices - v.vertices).sum(1).max())
        for k, v in p.panels.items()
    )


def measure(i, raw, prop, drafts, base, ref):
    if not (i == raw["rank"] == prop["rank"] == drafts["rank"]) or any(
        r["rank"] != i for r in base["rows"]
    ):
        raise ValueError("Misaligned predictions")
    src = raw["geometry"]
    initial = parse_output(compact(src), "geometry")[0]
    plans = programs(src, prop)
    plans["equal"].sort(key=key)
    keys = {pair(s.a, s.b) for s in initial.stitches}
    gt, truth = reference(ref)
    grade, info = intent_transfer(initial, gt, truth)
    ops = matched_ops(grade)
    original = base["trace"]
    before = bad(initial, ops)
    if (
        compact(ops) != compact(original["oracle"])
        or info["per_stitch"] != original["correspondence"]
        or sorted(before) != original["before"]
        or info["n_declared"]
        or len(keys) != len(initial.stitches)
    ):
        raise ValueError("Frozen scoring mismatch")
    complete = int(len(ops) == len(keys) == len(gt.stitches) > 0)
    results = []
    evidence = {}
    for m in ARMS:
        variant = drafts["variants"][m]
        row = {
            "rank": i,
            "method": m,
            "matched": len(ops),
            "complete": complete,
            "before": len(before),
            **dict.fromkeys(
                ["valid", "drawing_failed", "rejected", "solver_failed", "no_match", "blocked", "ceiling", "draft_over", "over", "fixed", "harmed", "t2", "directed", "cut_directed", "t1_fail", "drawing_max", "motion_um"],
                0,
            ),
        }
        results.append(row)
        if "error" in variant:
            row["drawing_failed"] = 1
            evidence[m] = {"error": variant["error"]}
            continue
        try:
            p = parse_output(compact(variant["geometry"]), "geometry")[0]
        except ERRORS as e:
            row["rejected"] = 1
            evidence[m] = {"error": str(e)}
            continue
        movement = displacement(initial, p)
        if (
            movement != variant["drawing_l1"]
            or movement > 42
            or [key(o) for o in plans[m]] != sorted(keys)
        ):
            raise ValueError("Invalid drawing budget or pair list")
        draft = bad(p, ops)
        blocked = impossible(p, ops)
        try:
            q = solve_local(p, plans[m])
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as e:
            row["solver_failed"] = 1
            evidence[m] = {"error": str(e)}
            continue
        motion = displacement(p, q)
        after = bad(q, ops)
        if motion > 10.00001 or not blocked <= after:
            raise ValueError("Invalid projection")
        report, _, seen = checked(q, grade)
        t1 = int(report["summary"]["T1"]["status"] == "fail")
        directed = int(complete and not after)
        row.update(
            valid=1,
            no_match=int(not ops),
            draft_over=len(draft),
            blocked=len(blocked),
            ceiling=int(complete and not blocked),
            over=len(after),
            fixed=len(before - after),
            harmed=len(after - before),
            t2=int(bool(ops) and seen == keys and t2_from_report(report)),
            directed=directed,
            cut_directed=directed * (1 - t1),
            t1_fail=t1,
            drawing_max=int(movement),
            motion_um=round(1000 * motion),
        )
        evidence[m] = {
            "bad": sorted(after),
            "draft": sorted(draft),
            "blocked": sorted(blocked),
            "vertices": {
                k: v.vertices.tolist()
                for k, v in q.panels.items()
                if not np.array_equal(v.vertices, p.panels[k].vertices)
            },
        }
    return results, evidence


def run(paired, refs, draw, rules, old, panels, out, pilot):
    baseline = read(old / "protocol.json")
    head = read(rules / "protocol.json")
    proposal = read(panels / "protocol.json")
    if (
        baseline["pilot"]
        or baseline["paired"] != digest(paired / "paired.json")
        or baseline["rules"] != proposal["rules"]
        or baseline["rules"] != digest(rules / "protocol.json")
        or head["drawing"] != digest(draw / "protocol.json")
        or head["rules"] != digest(rules / "rules.json")
        or read(draw / "protocol.json")["predictions"]
        != digest(draw / "predictions.json")
        or any(digest(Path(k)) != v for k, v in baseline["scripts"].items())
    ):
        raise ValueError("Frozen source mismatch")
    data = cohort(paired, refs)
    inputs = read(draw / "predictions.json")
    proposals = read(rules / "rules.json")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "panels": digest(panels / "protocol.json"),
            "old": digest(old / "scores.csv"),
            "paired": baseline["paired"],
            "baseline": digest(old / "protocol.json"),
        },
    )
    table = []
    for i in range(1, 1 + (8 if pilot else 500)):
        name = f"case_{i:03d}.json"
        path = out / name
        hashes = [digest(d / name) for d in (old, panels)]
        if not path.exists():
            results, evidence = measure(
                i,
                inputs[i - 1],
                proposals[i - 1],
                read(panels / name),
                read(old / name),
                data[i - 1],
            )
            record_json(path, {"hashes": hashes, "rows": results, "trace": evidence})
        stored = read(path)
        if stored["hashes"] != hashes or [
            (r["rank"], r["method"]) for r in stored["rows"]
        ] != [(i, m) for m in ARMS]:
            raise ValueError("Invalid checkpoint")
        table.extend(stored["rows"])
        if i % 20 == 0:
            print(i, flush=True)
    write(out / ("pilot.csv" if pilot else "scores.csv"), table)
    print("complete", len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "rules", "old", "panels", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
