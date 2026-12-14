"""Exchange two disjoint sets of reference operations on completely matched drawings."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_pair_readout import project
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import assess, grade, mapping_of
from score_coupled_images import cohort, displacement
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

METHODS = ("predicted", "mismatched", "values", "declared")
FIELDS = (
    "valid",
    "over",
    "directed",
    "t1_fail",
    "stable_cut",
    "verified",
    "t2",
    "correct",
    "side",
    "full_rule",
    "own",
    "joint",
    "iou_ppm",
    "f1_ppm",
    "motion_um",
)


def exchange(pred, gt):
    ops = {m: [] for m in METHODS}
    for a, b in zip(pred, gt, strict=True):
        if pair(*a[1:3]) != pair(*b[1:3]):
            raise ValueError("Address mismatch")
        same = a[0] == b[0] and (a[0] == "seam_equal" or tuple(a[1]) == tuple(b[1]))
        ops["predicted"].append(a)
        ops["declared"].append(b)
        ops["mismatched"].append(a if same else b)
        ops["values"].append(b if same and a[0] != "seam_equal" else a)
    return ops


def probe(e, x, ref):
    result = e["results"]
    base = result["program_raw"]
    if not base["complete"]:
        return None
    owner = x["owners"]["program"]
    trace = e["proof"][owner]
    item = x["entries"][owner]
    obj = item["drawing"]["geometry"]
    truth = reference(ref)
    labels = expected(*truth)
    tr = as_trace(trace["initial"])
    original = sorted(
        expand(obj, item["codes"]["predicted"]), key=lambda op: pair(*op[1:3])
    )
    ops = exchange(original, tr["oracle"])
    p = parse_output(compact(obj), "geometry")[0]
    info = {
        m: score(labels, obj["stitches"], z, tr["correspondence"])["all"]
        for m, z in ops.items()
    }
    pred = info["predicted"]
    if not (
        all(q["complete"] for q in info.values())
        and pred["three"] == result["program_predicted"]["correct"]
        and pred["side"] == result["program_predicted"]["side"]
        and info["values"]["three"] == pred["side"]
        and info["mismatched"]["side"] == base["matched"]
        and info["mismatched"]["three"]
        == base["matched"] - pred["side"] + pred["three"]
    ):
        raise ValueError("Exchange failed")
    cache = {}
    scores = {}
    proofs = {}
    for m in ("predicted", "declared"):
        v = result["program_" + m]
        scores[m] = {k: v[k] for k in FIELDS}
        cache[compact(ops[m])] = m
    initial = failures(p)
    ctx = None
    for m in ("mismatched", "values"):
        key = compact(ops[m])
        if key in cache:
            scores[m] = scores[cache[key]]
            proofs[m] = {"reuse": cache[key]}
            continue
        if ctx is None:
            ctx = mapping_of(p, ref, tr)
        step = project({m: ops[m]}, p)[m]
        z, q = assess(p, step, tr, base, initial)
        v = {k: z.get(k, 0) for k in FIELDS}
        proof = None
        v.update(
            side=info[m]["side"],
            correct=info[m]["three"],
            full_rule=info[m]["full_rule"],
        )
        if q is not None:
            post, proof = grade(q, ctx, tr, z)
            for k in FIELDS:
                if k in post:
                    v[k] = post[k]
            v["motion_um"] = round(1000 * displacement(p, q))
            v["own"] = int(all(residual(q, o) <= 3 for o in ops[m]))
            v["joint"] = v["verified"] * v["own"] * v["full_rule"]
        scores[m] = v
        proofs[m] = {"step": step, "final": proof}
        cache[key] = m
    return {"scores": scores, "proof": proofs, "matched": base["matched"], "ops": ops}


def tables(rows):
    out = []
    for t in ("all", "none", "modal", "other", "unseen", "seen"):
        group = [r for r in rows if t in r["tags"]]
        if not group:
            continue
        g = [r["item"] for r in group if r["item"]]
        for m in METHODS:
            z = {k: sum(r["scores"][m][k] for r in g) for k in FIELDS}
            for k in ("iou_ppm", "f1_ppm", "motion_um"):
                z[k] = round(z[k] / max(1, len(g)))
            for k in ("verified", "joint", "t2"):
                for label, d in (("gain", 1), ("loss", -1)):
                    z[k + "_" + label] = sum(
                        v["scores"][m][k] - v["scores"]["predicted"][k] == d for v in g
                    )
            out.append(
                dict(
                    support=t,
                    method=m,
                    n=len(group),
                    complete=len(g),
                    matched=sum(r["matched"] for r in g),
                    **z,
                )
            )
    return {"scores.csv": out}


def run(paired, refs, draw, graded, out, first):
    xm, xf = inputs(draw, "all", "draw_planned_stitches")
    gm, gf = inputs(graded, "all", "evaluate_planned_stitches")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not xm["small"]
        and not gm["small"]
        and gm["refs"] == digest(refs)
        and gm["draw"] == digest(draw / "protocol.json")
        and gm["transfer"] == digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Bad source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "run_free_boundary",
                    "score_rule_recovery",
                    "score_coupled_images",
                    "grade_stitch_vertex",
                    "score_stitch_program",
                    "draw_port_stream",
                    "guard_cut_geometry",
                    "solve_local_seam_graph",
                    "free_pair_readout",
                    "evaluate_planned_stitches",
                )
            ),
            "paired": digest(paired / "paired.json"),
            "sources": [digest(z / "all/done.json") for z in (draw, graded)],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "exchange_planned_errors")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            r = checked(out, pilot, i)
        else:
            x, e = checked(draw, xf, i), checked(graded, gf, i)
            if e["input"][0] != xf[name]:
                raise ValueError("Changed input")
            r = {
                "rank": i,
                "source": stamp,
                "input": gf[name],
                "tags": e["tags"],
                "item": probe(e, x, ref),
            }
            record_json(out / name, r)
        files[name] = digest(out / name)
        rows.append(r)
        if i % 40 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 388):
        raise ValueError("Missing case")
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "graded", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
