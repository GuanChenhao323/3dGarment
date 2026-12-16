"""Check independent garment outcomes and predicted instructions at both closure stages."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_simultaneous import ARMS, fetch, previous, setup
from free_boundary_lengths import restore
from grade_port_stream import RULES, evaluate
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact, expand

FIELDS = (
    "valid",
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "complete",
    "over",
    "matched",
    "verified",
    "exact_verified",
    "t1_fail",
    "strict",
    "t2",
    "iou_ppm",
    "f1_ppm",
    "fixed",
    "harmed",
)
EXTRA = (
    "draft_pass",
    "self_pass",
    "self_verified",
    "draft_bad",
    "final_bad",
    "initial_cut_fail",
    "requests",
    "pinned_over",
    "pinned",
    "nonmodal_hit",
    "nonmodal",
    "stalled",
    "shift_um",
    "chord_um",
    "same_as_free",
)
VERSIONS = ("two", "joint")


def self_check(item, free, anchor):
    result = dict.fromkeys(EXTRA, 0)
    d = item["drawing"]
    if d["status"] != "ok":
        return result
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = expand(obj, item["rules"])
    result["requests"] = len(ops)
    result["draft_bad"] = sum(residual(p, o) > 3 for o in ops)
    result["draft_pass"] = int(bool(ops) and not result["draft_bad"])
    result["initial_cut_fail"] = int(bool(failures(p)))
    shift = []
    chords = []
    for a, b in zip(obj["panels"], free["drawing"]["geometry"]["panels"], strict=True):
        if {k: v for k, v in a.items() if k != "verts"} != {
            k: v for k, v in b.items() if k != "verts"
        }:
            raise ValueError("Changed placement or control")
        pts = np.asarray(a["verts"])
        shift.extend(np.abs(pts - np.asarray(b["verts"])).sum(axis=1))
        chords.extend(np.roll(pts, -1, axis=0) - pts)
    result["shift_um"] = round(1000 * max(shift))
    result["same_as_free"] = int(max(shift) < 1e-4)
    result["chord_um"] = round(
        1000
        * np.sqrt(np.mean(np.sum((np.array(chords) - free["vectors"]) ** 2, axis=1)))
    )
    if "stats" in item:
        stats = item["stats"]
        result["stalled"] = stats["stalled"]
        if (
            stats["from_free_um"] != result["shift_um"]
            or abs(stats["chord_rms_um"] - result["chord_um"]) > 1
        ):
            raise ValueError("Unexpected motion")
    ev = item["solution"]
    if ev["status"] == "ok":
        q = restore(p, **ev["step"])
        result["final_bad"] = sum(residual(q, o) > 3 for o in ops)
        result["self_pass"] = int(bool(ops) and not result["final_bad"])
        old = anchor["ops"] if anchor else []
        result["pinned"] = len(old)
        result["pinned_over"] = sum(residual(q, o) > 3 for o in old)
        donors = {tuple(o[1]) for o in ops if o[0] == "gather"}
        subset = [o for o in old if o[0] == "gather" and abs(o[3] - 1.1) > 1e-6]
        result["nonmodal"] = len(subset)
        result["nonmodal_hit"] = sum(
            tuple(o[1]) in donors and residual(q, o) <= 3 for o in subset
        )
    return result


def grade_one(ref, draw, block, old, prior):
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    free = block[0]["drafts"]["free"]
    _, s, c = block
    anchor = prior["proof"]["late"]["initial"]
    scores = {}
    proof = {}
    for m in ARMS:
        a = previous(m, s, c)
        b = draw["entries"][draw["owners"][m]]
        if a["rules"] != b["rules"]:
            raise ValueError("Changed requests")
        past = old["scores"][m]
        r = self_check(a, free, anchor)
        if any(
            past[k] != r[k]
            for k in ("pinned", "pinned_over", "nonmodal", "nonmodal_hit")
        ):
            raise ValueError("Changed reference anchors")
        r.update({k: past[k] for k in FIELDS})
        r["self_verified"] = r["self_pass"] * r["verified"]
        scores["two_" + m] = r
        owner = draw["owners"][m]
        if owner != m:
            scores["joint_" + m] = scores["joint_" + owner]
            proof[m] = {"owner": owner}
            continue
        d = b["drawing"]
        exact = int(
            d["status"] == "ok" and contour_key(*structure(d["geometry"])) == target
        )
        result, trace = evaluate(
            ref,
            target,
            truth,
            {"drawing": d, "solutions": dict.fromkeys(RULES, b["solution"])},
            exact,
        )
        proof[m] = trace
        z = self_check(b, free, anchor)
        z.update({k: result["program"][k] for k in FIELDS})
        z["self_verified"] = z["self_pass"] * z["verified"]
        scores["joint_" + m] = z
    return scores, proof


def run(paired, refs, vec, source, control, grade, base, root, first):
    out = root / "grade"
    draw = root / "draw"
    roots, ff, hashes = setup(vec, source, control)
    meta, files = inputs(draw, "first" if first else "all", "draw_simultaneous")
    gm, gf = inputs(grade, "all", "grade_geometry_controls")
    bm, bf = inputs(base, "all", "grade_panel_vectors")
    if (
        meta["inputs"] != hashes
        or meta["plan"] != digest(Path("docs/simultaneous-closure.md"))
        or any(
            digest(Path("sewable", k + ".py")) != v for k, v in meta["modules"].items()
        )
        or not gm["refs"] == bm["refs"] == digest(refs)
        or gm["inputs"][:4]
        != [digest(p / "protocol.json") for p in (control, vec, base, source)]
        or not root.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Mixed protocols")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "draw": digest(draw / "protocol.json"),
            "refs": digest(refs),
            "paired": digest(paired / "paired.json"),
            "baselines": [digest(p / "all/done.json") for p in (grade, base)],
            "helpers": signature(
                (
                    "draw_simultaneous",
                    "grade_geometry_controls",
                    "grade_panel_vectors",
                    "grade_port_stream",
                    "guard_cut_geometry",
                    "score_stitch_program",
                    "score_coupled_images",
                    "run_free_boundary",
                    "solve_local_seam_graph",
                    "free_boundary_lengths",
                    "stitch_topology",
                )
            ),
            "modules": {
                **meta["modules"],
                "eval/metrics": digest(Path("sewable/eval/metrics.py")),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_simultaneous")[1]
    saved = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        name, hashes, block = fetch(roots, ff, i)
        d = checked(draw, files, i)
        g = checked(grade, gf, i)
        b = checked(base, bf, i)
        if (
            d["input"] != hashes
            or b["input"] != hashes[0]
            or g["input"][:4] != [hashes[2], hashes[0], bf[name], hashes[1]]
        ):
            raise ValueError("Drawing drift")
        scores, proof = grade_one(ref, d, block, g, b)
        row = json.loads(
            compact(
                {
                    "source": stamp,
                    "rank": i,
                    "input": files[name],
                    "old": gf[name],
                    "unseen": g["unseen"],
                    "scores": scores,
                    "proof": proof,
                }
            )
        )
        if pilot and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 10 == 0:
            print("grade", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "vec", "source", "control", "grade", "base", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
