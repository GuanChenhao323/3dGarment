"""Score declarations before solving on the unaltered, independently matched joint output."""

import argparse
from pathlib import Path

import numpy as np
from check_planned_controls import hits, rejected
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_boundary_bundles import STRATA
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact, expand

READERS = ("equal", "lookup", "predicted", "anonymous", "bundle")
PAIRS = (
    ("predicted", "anonymous"),
    ("bundle", "anonymous"),
    ("anonymous", "lookup"),
    ("bundle", "predicted"),
)
METRICS = (
    "full_rule",
    "full_side",
    "all_three",
    "ease_three",
    "gather_three",
    "other_gather_three",
)


def claims(ref, entry, extra):
    truth = reference(ref)
    labels = expected(*truth)
    d = entry["drawing"]
    if d["status"] != "ok":
        z = rejected(labels)["claims"]["predicted"]
        return {k: z for k in READERS}, None
    obj = d["geometry"]
    pattern = parse_output(compact(obj), "geometry")[0]
    _, info = intent_transfer(pattern, *truth)
    if info["n_declared"]:
        raise ValueError("Reference leakage")
    tr = info["per_stitch"]
    codes = {**entry["codes"], **extra}
    if set(codes) != set(READERS) or any(len(c) != len(tr) for c in codes.values()):
        raise ValueError("Missing request")
    z = {k: hits(labels, obj, expand(obj, codes[k]), tr) for k in READERS}
    if any(
        v["all_match"] != info["n_gt_match"] or v["all_target"] != len(labels)
        for v in z.values()
    ):
        raise ValueError("Mapping drift")
    return z, tr


def tables(rows):
    scores = []
    pairs = []
    for s in STRATA:
        records = [r["claims"] for r in rows if s in r["tags"]]
        if not records:
            continue
        for k in READERS:
            scores.append(
                dict(
                    support=s,
                    method=k,
                    n=len(records),
                    **{j: sum(z[k][j] for z in records) for j in records[0][k]},
                )
            )
        for a, b in PAIRS:
            delta = np.array([[v[a][k] - v[b][k] for k in METRICS] for v in records])
            for k, x, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                p = effect(s, a, b, k, x, ci)
                if not k.startswith("full_"):
                    p["p_ppm"] = ""
                pairs.append(p)
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, draw, roles, grade, out, first):
    part = "first" if first else "all"
    dm, df = inputs(draw, "all", "draw_boundary_bundles")
    rm, rf = inputs(roles, "all", "read_bundle_roles")
    gm, gf = inputs(grade, "all", "grade_boundary_bundles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == rm["paired"] == digest(paired / "paired.json")
        and rm["draw"] == digest(draw / "all/done.json")
        and gm["refs"] == digest(refs)
        and gm["decoded"] == dm["decoded"]
    ):
        raise ValueError("Cohort mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "check_planned_controls",
                    "score_stitch_program",
                    "score_rule_recovery",
                    "score_coupled_images",
                    "draw_port_stream",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "refs": gm["refs"],
            "transfer": digest(Path("sewable/eval/sewability.py")),
            "roles": digest(roles / "all/done.json"),
            "grade": digest(grade / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "score_bundle_claims")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        d = checked(draw, df, i)
        r = checked(roles, rf, i)
        g = checked(grade, gf, i)
        if d["input"] != g["input"] or r["draw"] != df[name]:
            raise ValueError("Mixed ranks")
        z, tr = claims(ref, d["entries"][d["owners"]["joint"]], r["codes"])
        v = {
            "rank": i,
            "source": stamp,
            "roles": rf[name],
            "tags": g["tags"],
            "claims": z,
            "trace": tr,
        }
        if pilot and i <= 120 and compact(checked(out, pilot, i)) != compact(v):
            raise ValueError("Pilot drift")
        record_json(out / name, v)
        files[name] = digest(out / name)
        rows.append(v)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["paired", "refs", "draw", "roles", "grade", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
