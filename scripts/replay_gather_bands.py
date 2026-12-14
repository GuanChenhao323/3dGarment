"""Re-evaluate interval certificates and rescore a witness for the model's own program."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from gather_band_bound import widen, witness
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit
from score_coupled_images import cohort, displacement
from score_stitch_program import checked, matched_ops, parse_output, reference
from seam_reach import locked
from shared_endpoint_bound import lower, model, worst
from solve_local_seam_graph import residual

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import ARMS, compact


def check(problem, c):
    if c["status"] != "excluded":
        return 0
    value = lower(problem, c["dual"])
    if value <= 3.00001 or abs(value - c["bound"]) > 1e-7:
        raise ValueError("Invalid interval exclusion")
    return 1


def restore(p, ops, sol):
    q = p.copy()
    if set(q.panels) != set(sol["vertices"]):
        raise ValueError("Missing panel")
    for name, panel in q.panels.items():
        panel.vertices[:] = sol["vertices"][name]
        panel.sync_edges()
    if not (
        displacement(p, q) <= 10.000001
        and worst(q, ops) <= 3
        and abs(worst(q, ops) - sol["worst"]) <= 1e-7
        and all(
            np.array_equal(q.panels[k].vertices[i], p.panels[k].vertices[i])
            for k, i in locked(p)
        )
    ):
        raise ValueError("Invalid coordinate witness")
    return q


def replay(data, arm, text, truth):
    p, pred, err = parse_output(text, arm)
    graph, info = intent_transfer(p, *truth)
    ops = matched_ops(graph)
    if len(ops) != len(p.stitches) or len(ops) != len(truth[0].stitches):
        raise ValueError("Missing reference address")
    iv = dict(data["intervals"])
    base = model(p, ops)
    counts = Counter(
        reference=check(base, data["reference"]),
        semantic=check(widen(base, ops, iv), data["semantic"]),
        free=check(widen(base, ops, dict.fromkeys(iv, (1.1, math.inf))), data["free"]),
    )
    if len(data["grid"]) != 39:
        raise ValueError("Incomplete sweep")
    for j, t in enumerate(data["grid"], 22):
        if t["lo"] != j / 20 or t["hi"] != ((j + 1) / 20 if j < 60 else None):
            raise ValueError("Noncontiguous sweep")
        intervals = dict.fromkeys(iv, (t["lo"], t["hi"] or math.inf))
        bad = check(widen(base, ops, intervals), t["certificate"])
        counts["excluded_bins"] += bad
        if t["witness"]:
            if bad or not t["lo"] <= t["probe"] <= (t["hi"] or math.inf):
                raise ValueError("Contradiction")
            alt = [[*v[:3], t["probe"]] if i in iv else v for i, v in enumerate(ops)]
            q = restore(p, alt, t["witness"])
            counts["witness_bins"] += 1
            counts["witness_fails_reference"] += int(worst(q, ops) > 3)
    sol = None
    after = None
    if arm == "program" and not err:
        counts["predicted_excluded"] = check(model(p, pred), data["predicted"])
        sol = witness(p, pred)
        if sol:
            if counts["predicted_excluded"]:
                raise ValueError("Contradictory witness")
            q = restore(p, pred, sol)
            report, _, seen = checked(q, graph)
            post, after = audit(q, *truth, info["per_stitch"])
            counts.update(
                {
                    "own": 1,
                    "own_worst_um": round(worst(q, pred) * 1000),
                    "oracle_worst_um": round(worst(q, ops) * 1000),
                    "motion_um": round(displacement(p, q) * 1000),
                    "over": sum(int(residual(q, t) > 3) for t in ops),
                    "cut": int(report["summary"]["T1"]["status"] == "fail"),
                    "t2": int(len(seen) == len(ops) and t2_from_report(report)),
                    "stable": int(post["same_match"] == len(ops)),
                    "post_directed": post["post_directed"],
                    "f1_ppm": post["f1_ppm"],
                    "iou_ppm": post["iou_ppm"],
                }
            )
    return {"counts": dict(counts), "witness": sol, "after": after}


def run(study, pred, grades, bands, refs, out, first):
    part = "first" if first else "all"
    root = pred / "first" if first else pred
    meta, files = inputs(bands, part, "audit_gather_bands")
    prior, graded = inputs(grades, part, "grade_exhausted_prefix")
    done = read(root / "graded.json")
    n = 8 if first else 500
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and meta["grades"] == digest(grades / "protocol.json")
        and prior["refs"] == digest(refs)
        and done["n"] == n
        and done["protocol"] == digest(root / "grade/protocol.json")
        and read(root / "grade/protocol.json")["reference"] == prior["refs"]
    ):
        raise ValueError("Changed grades")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": meta["helpers"],
            "source": digest(bands / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "replay_gather_bands")[1]
    output = {}
    groups = {arm: Counter() for arm in ARMS}
    cases = read(root / "inputs.json")["cases"]
    for i, ref in enumerate(cohort(study / "paired", refs)[:n], 1):
        name = f"case_{i:03d}.json"
        if (
            files[name] != digest(bands / name)
            or cases[i - 1]["garment_id"] != ref["garment_id"]
        ):
            raise ValueError("Wrong source")
        row = read(bands / name)
        if (
            row["source"] != digest(bands / "protocol.json")
            or row["rank"] != i
            or row["input"] != graded[name]
        ):
            raise ValueError("Wrong record")
        if pilot and i <= 8:
            if digest(out / name) != pilot[name]:
                raise ValueError("Changed pilot")
            result = read(out / name)
        else:
            result = {"rank": i, "source": stamp, "input": files[name]}
            for arm in ARMS:
                if not row[arm]:
                    continue
                batch, pos = divmod(i - 1, 8)
                path = root / arm / f"batch_{8 * batch + 1:04d}.json"
                if digest(path) != done["batches"][arm][batch]:
                    raise ValueError("Changed generation")
                result[arm] = replay(
                    row[arm], arm, read(path)["texts"][pos], reference(ref)
                )
            record_json(out / name, json.loads(compact(result)))
        if result["source"] != stamp or result["input"] != files[name]:
            raise ValueError("Changed evidence")
        for arm in ARMS:
            if arm in result:
                groups[arm]["eligible"] += 1
                groups[arm].update(result[arm]["counts"])
        output[name] = digest(out / name)
    keys = sorted(set().union(*groups.values()))
    scores = [dict(arm=a, n=n, **{k: x[k] for k in keys}) for a, x in groups.items()]
    finish(out, part, output, {"scores.csv": scores})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "pred", "grades", "bands", "refs", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
