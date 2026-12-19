"""Intervene on requests for the 14 newly complete Adaptive patterns."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_curve_assignment import solve_once
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_curve_assignment import score
from grade_stitch_vertex import sealed
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact, expand, pack

MODES = ("predicted", "type", "side", "amount", "all")
CATS = ("type", "side", "amount", "within")


def change(a, b, mode):
    if mode == "predicted":
        return a
    if mode == "all":
        return b
    if not a or not b or a[0] != b[0]:
        return b if mode == "type" else a
    if a[1] != b[1]:
        return [a[0], b[1], a[2]] if mode == "side" else a
    return b if mode == "amount" else a


def discrepancy(hits):
    for flag, k in (("kind", "type"), ("side", "side"), ("three", "amount")):
        if not hits.get(flag):
            return k
    return "within"


def locate(obj, predicted, trace, targets, solution):
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **solution["step"])
    errors = []
    passed = own_bad = 0
    lookup = {pair(*op[1:3]): op for op in trace["ops"]}
    for stitch, op, link in zip(
        obj["stitches"], expand(obj, predicted), trace["correspondence"], strict=True
    ):
        a, b = stitch[:2]
        ga, gb = link["gt"]
        kind, donor, v, length = targets[pair(ga, gb)]
        first = tuple(a if tuple(ga) == donor else b)
        oracle = lookup[pair(a, b)]
        if (
            link["source"] != "gt_match"
            or kind != oracle[0]
            or (
                kind != "seam_equal"
                and (first != tuple(oracle[1]) or abs(v - oracle[3]) > 1e-9)
            )
        ):
            raise ValueError("Bad transfer")
        error = discrepancy(agreement(kind, v, length, op, first))
        passed += int(error == "within")
        own_bad += int(residual(q, op) > 3)
        if residual(q, oracle) > 3:
            errors.append(
                {
                    "stitch": link["stitch"],
                    "reason": error,
                    "expected": kind,
                    "predicted": op[0],
                }
            )
    return errors, passed, own_bad


def evaluate(rec, drawing, ref):
    z = rec["scores"]["adaptive"]
    trace = rec["proof"]["adaptive"]["initial"]
    entry = drawing["outputs"]["adaptive"]
    d = entry["closed"]["drawing"]
    obj = d["geometry"]
    pred = drawing["rules"]
    oracle = pack(obj, trace["ops"])
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    req = expected(*truth)
    errors, hits, own_bad = locate(obj, pred, trace, req, entry["solution"])
    if len(errors) != z["over"] or hits != z["hits"] or own_bad != z["final_bad"]:
        raise ValueError("Seam check changed")
    results = {}
    cache = {}
    for m in MODES:
        rules = [change(x, y, m) for x, y in zip(pred, oracle, strict=True)]
        key = compact(rules)
        if key not in cache:
            sol = json.loads(compact(solve_once(d, rules)))
            item = {"drawing": d, "solution": sol, "rules": rules}
            quality, before, proof = score(
                item, entry["free"], ref, target, truth, req, z
            )
            if (
                before != rec["raw"]["adaptive"]
                or json.loads(compact(proof["initial"])) != trace
            ):
                raise ValueError("Initial assignment changed")
            if m == "predicted" and (quality != z or sol != entry["solution"]):
                raise ValueError("Predicted solution changed")
            cache[key] = {"solution": sol, "score": quality, "proof": proof}
        results[m] = {**cache[key], "rules": rules}
    return json.loads(compact({"errors": errors, "methods": results}))


def tables(rows):
    output = []
    for m in MODES:
        scores = [r["methods"][m]["score"] for r in rows]
        prev = [r["methods"]["predicted"]["score"] for r in rows]
        pairs = list(zip(scores, prev, strict=True))
        output.append(
            {
                "method": m,
                "n": len(rows),
                "changed": sum(
                    r["methods"][m]["rules"] != r["methods"]["predicted"]["rules"]
                    for r in rows
                ),
                "verified": sum(a["verified"] for a in scores),
                "gain": sum(a["verified"] > b["verified"] for a, b in pairs),
                "loss": sum(a["verified"] < b["verified"] for a, b in pairs),
                "rescued_residual": sum(
                    a["verified"] and b["over"] > 0 for a, b in pairs
                ),
                "invalid": sum(not a["valid"] for a in scores),
                "over": sum(a["over"] > 0 for a in scores),
                "over_seams": sum(a["over"] for a in scores),
                "any_cut": sum(a["t1_fail"] for a in scores),
                "cut_only": sum(a["t1_fail"] and not a["over"] for a in scores),
                "other": sum(
                    a["valid"] and not (a["verified"] or a["t1_fail"] or a["over"])
                    for a in scores
                ),
            }
        )
    counts = []
    for k in CATS:
        for pred in ("seam_equal", "ease", "gather"):
            for ref in ("seam_equal", "ease", "gather"):
                nums = [
                    sum(
                        e["reason"] == k
                        and e["predicted"] == pred
                        and e["expected"] == ref
                        for e in r["errors"]
                    )
                    for r in rows
                ]
                if sum(nums):
                    counts.append(
                        {
                            "reason": k,
                            "predicted": pred,
                            "expected": ref,
                            "n": len(nums),
                            "affected": sum(bool(n) for n in nums),
                            "seams": sum(nums),
                        }
                    )
    totals = []
    for k in CATS:
        ns = [sum(e["reason"] == k for e in r["errors"]) for r in rows]
        totals.append(
            {
                "reason": k,
                "n": len(ns),
                "affected": sum(bool(n) for n in ns),
                "seams": sum(ns),
            }
        )
    return {
        "replay_scores.csv": output,
        "replay_types.csv": counts
        or [
            {
                "reason": "none",
                "predicted": "none",
                "expected": "none",
                "n": len(rows),
                "affected": 0,
                "seams": 0,
            }
        ],
        "replay_totals.csv": totals,
    }


def run(root, paired, refs, first, published):
    private(root)
    meta, grades = inputs(root / "orbit_grade", "all", "grade_orbit_margin")
    _, draws = inputs(root / "orbit_draw", "all", "draw_orbit_margin")
    if (
        meta["paired"] != digest(paired / "paired.json")
        or meta["refs"] != digest(refs)
        or meta["plan"] != digest(Path("docs/orbit-training.md"))
    ):
        raise ValueError("Wrong evaluation")
    truth = cohort(paired, refs)
    chosen = []
    for i in range(1, 501):
        z = checked(root / "orbit_grade", grades, i)["scores"]
        if z["adaptive"]["complete"] and not z["graph"]["complete"]:
            chosen.append(i)
    if len(chosen) != 14:
        raise ValueError("Wrong subgroup")
    out = root / "orbit_replay"
    plan = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/orbit-replay.md")),
        "helpers": signature(
            (
                "grade_orbit_margin",
                "grade_curve_assignment",
                "draw_curve_assignment",
                "score_rule_recovery",
                "free_boundary_lengths",
                "predict_receiver",
                "free_pair_readout",
            )
        ),
        "origins": [
            digest(root / k / "all/done.json") for k in ("orbit_grade", "orbit_draw")
        ],
        "chosen": chosen,
    }
    if published:
        m, archive = inputs(out, "all", "orbit_replay")
        if m != plan:
            raise ValueError("Source changed")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", plan)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    rows = []
    saved = {}
    for i in chosen[:2] if first else chosen:
        name = f"case_{i:03d}.json"
        r = checked(root / "orbit_grade", grades, i)
        draw = checked(root / "orbit_draw", draws, i)
        if r["input"]["orbit_draw"] != draws[name]:
            raise ValueError("Unpaired")
        row = {
            "source": stamp,
            "rank": i,
            "input": [grades[name], draws[name]],
            **evaluate(r, draw, truth[i - 1]),
        }
        if pilot and i in chosen[:2] and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("Replay drift")
        else:
            record_json(out / name, row)
        rows.append(row)
        saved[name] = digest(out / name)
    part = "first" if first else "all"
    result = tables(rows)
    if not published:
        finish(out, part, saved.copy(), result)
    from check_plan_evidence import render

    for name, records in result.items():
        path = out / part / name
        if path.read_bytes() != render(records) or (
            published and path.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Table mismatch")
        saved[part + "/" + name] = digest(path)
        print(name, digest(path))
    if saved != sealed(out, part):
        raise ValueError("Missing outputs")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "paired", "refs"):
        parser.add_argument(arg, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
