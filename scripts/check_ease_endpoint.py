"""Independent score and ease usage audit for a stricter internal ease target."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import assess, grade, mapping_of
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval
from target_ease_endpoint import target

from sewable.gen.stitch_program import compact, expand

FIELDS = (
    "valid",
    "solver_failed",
    "complete",
    "matched",
    "directed",
    "t1_fail",
    "over",
    "fixed",
    "harmed",
    "t2",
    "strict",
    "verified",
    "full_rule",
    "own",
    "joint",
    "iou_ppm",
    "f1_ppm",
    "motion_um",
)
MEANS = ("iou_ppm", "f1_ppm", "motion_um")
METRICS = (
    "t2",
    "strict",
    "verified",
    "own",
    "joint",
    "iou_ppm",
    "f1_ppm",
    "over",
    "used",
    "error_um",
)


def diff(p, a, b):
    return p.edge(tuple(a)).length() - p.edge(tuple(b)).length()


def volume(q, addresses):
    errors = used = excess = 0
    for a, b, actual in addresses:
        v = diff(q, a, b) if q is not None else 0
        errors += abs(v - actual)
        used += int(v > 1)
        excess += max(v, 0)
    return {
        "ease": len(addresses),
        "used": used,
        "error_um": round(1000 * errors),
        "excess_um": round(1000 * excess),
        "source_um": round(1000 * sum(max(t, 0) for _, _, t in addresses)),
    }


def measure(job):
    i, stamp, h, ref, x, c, e, j, z = job
    owner = x["owners"]["program"]
    entry = x["entries"][owner]
    ctrl = c["entries"][owner]
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = sorted(expand(obj, entry["codes"]["predicted"]), key=lambda o: pair(*o[1:3]))
    tr = as_trace(e["proof"][owner]["initial"])
    truth = reference(ref)
    labels = expected(*truth)
    gt = truth[0]
    addresses = []
    for stitch, link in zip(obj["stitches"], tr["correspondence"], strict=True):
        if link["source"] != "gt_match" or link["type"] != "ease":
            continue
        ga, gb = map(tuple, link["gt"])
        a, b = stitch[:2]
        if labels[pair(ga, gb)][1] != ga:
            ga, gb, a, b = gb, ga, b, a
        addresses.append((a, b, diff(gt, ga, gb)))
    score = {}
    lookup = {**entry["solutions"], **ctrl["solutions"]}[ctrl["owners"]["lookup"]]
    for m, step in (("predicted", entry["solutions"]["predicted"]), ("lookup", lookup)):
        original = j["results"]["program_" + m]
        if (
            step["status"] != "ok"
            or not original["valid"]
            or original["ease_match"] != len(addresses)
        ):
            raise ValueError("Expected a scored control")
        q = restore(p, **step["step"])
        if sum(residual(q, t) > 3 for t in tr["oracle"]) != original["over"]:
            raise ValueError("Replay failed")
        score[m] = {k: original[k] for k in FIELDS}
        score[m].update(volume(q, addresses))
    proof = None
    aim = target(ops)
    touched = int(aim != ops)
    if not touched:
        if z["status"] != "same":
            raise ValueError("Extra operation")
        score["endpoint"] = score["predicted"]
    else:
        if z["aim"] != aim:
            raise ValueError("Target mismatch")
        v, q = assess(p, z["step"], tr, e["results"]["program_raw"], failures(p))
        v.update(own=0, full_rule=score["predicted"]["full_rule"])
        if q is not None:
            post, proof = grade(q, mapping_of(p, ref, tr), tr, v)
            v.update(
                post,
                own=int(all(residual(q, t) <= 3 for t in ops)),
                motion_um=round(1000 * displacement(p, q)),
            )
            v["joint"] = v["verified"] * v["own"] * v["full_rule"]
        score["endpoint"] = {k: v.get(k, 0) for k in FIELDS}
        score["endpoint"].update(volume(q, addresses))
    return {
        "rank": i,
        "source": stamp,
        "input": h,
        "tags": j["tags"] + (["changed"] if touched else ["unchanged"]),
        "scores": score,
        "proof": proof,
    }


def tables(rows):
    summary = []
    pairs = []
    for tag in (
        "all",
        "changed",
        "unchanged",
        "unseen",
        "seen",
        "none",
        "modal",
        "other",
    ):
        g = [r["scores"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for m in ("predicted", "lookup", "endpoint"):
            sums = {k: sum(v[m][k] for v in g) for k in g[0][m]}
            for k in MEANS:
                sums[k] = round(sums[k] / len(g))
            summary.append(dict(support=tag, method=m, n=len(g), **sums))
        for b in ("predicted", "lookup"):
            d = np.array(
                [
                    [
                        (v["endpoint"][k] - v[b][k])
                        / (
                            1e6
                            if k.endswith("_ppm")
                            else 1000
                            if k == "error_um"
                            else 1
                        )
                        for k in METRICS
                    ]
                    for v in g
                ]
            )
            for k, a, ci in zip(METRICS, d.T, interval(d), strict=True):
                r = effect(tag, "endpoint", b, k, a, ci)
                if k in ("over", "used", "error_um", *MEANS):
                    r["p_ppm"] = ""
                pairs.append(r)
    return {"scores.csv": summary, "pairs.csv": pairs}


def run(paired, refs, draw, ctrl, graded, joined, solve, out, first):
    part = "first" if first else "all"
    roots = [draw, ctrl, graded, joined, solve]
    names = [
        "draw_planned_stitches",
        "control_planned_rules",
        "evaluate_planned_stitches",
        "join_planned_rules",
        "target_ease_endpoint",
    ]
    studies = [
        inputs(r, part if r == solve else "all", name)
        for r, name in zip(roots, names, strict=True)
    ]
    gm = studies[2][0]
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and gm["refs"] == digest(refs)
        and gm["transfer"] == digest(Path("sewable/eval/sewability.py"))
        and studies[-1][0]["draw"] == digest(draw / "all/done.json")
        and studies[3][0]["sources"][0] == digest(graded / "protocol.json")
    ):
        raise ValueError("Source mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "target_ease_endpoint",
                    "grade_stitch_vertex",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "free_boundary_lengths",
                    "run_free_boundary",
                    "score_coupled_images",
                    "draw_port_stream",
                    "guard_cut_geometry",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "paired": digest(paired / "paired.json"),
            "sources": [digest(p / "protocol.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "check_ease_endpoint")[1]
    files = {}
    rows = []

    def jobs():
        for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
            name = f"case_{i:03d}.json"
            h = [f[name] for _, f in studies]
            if pilot and i <= 120:
                r = checked(out, pilot, i)
                if r["input"] != h:
                    raise ValueError("Pilot drift")
                rows.append(r)
                files[name] = digest(out / name)
                continue
            x, c, e, j, z = (
                checked(root, f, i) for root, (_, f) in zip(roots, studies, strict=True)
            )
            if not (
                e["input"][0] == c["input"] == z["input"] == h[0]
                and j["input"][0] == h[2]
            ):
                raise ValueError("Different drawing")
            yield i, stamp, h, ref, x, c, e, j, z["result"]

    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        for r in pool.map(measure, jobs()):
            name = f"case_{r['rank']:03d}.json"
            record_json(out / name, r)
            rows.append(r)
            files[name] = digest(out / name)
            if r["rank"] % 40 == 0:
                print(r["rank"], flush=True)
    if len(rows) != (8 if first else 388):
        raise ValueError("Missing inputs")
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "ctrl", "graded", "joined", "solve", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
