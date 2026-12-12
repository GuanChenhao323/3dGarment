"""Independently match and verify the receiver experiment, including rejected paths."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_direct_feasibility import solve
from audit_gather_conflicts import merge
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import family, finish
from direct_gather_mode import helpers as score_helpers
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, RAW, evaluate
from grade_stitch_vertex import sealed
from predict_receiver import ARMS, POLICIES, helpers
from predict_stitch_program import digest, read, record_json
from score_anonymous import inventory
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

TESTS = (
    [("shared", "shared", "independent", "independent")]
    + [(m, m, m, k) for m in ARMS for k in POLICIES if k != m]
    + [("shared", k, "independent", k) for k in POLICIES]
)
COLUMNS = ("gathers", "eligible", "within", "error_um")


def local(p, truth, ops):
    mapping = {pair(*op[1:3]): op for op in ops}
    out = dict.fromkeys(COLUMNS, 0)
    for t in truth:
        if t[0] != "gather" or round(t[3], 5) == 1.1:
            continue
        out["gathers"] += 1
        pred = mapping[pair(*t[1:3])]
        if pred[0] != "gather" or tuple(pred[1]) != tuple(t[1]):
            continue
        out["eligible"] += 1
        delta = p.edge(tuple(t[1])).length() * abs(1 / t[3] - 1 / pred[3])
        out["within"] += int(delta <= 3.0)
        out["error_um"] += round(1000 * delta)
    return out


def diagnose(d, rules, stats, proof):
    default = {k: {"feasible": 0, **dict.fromkeys(COLUMNS, 0)} for k in POLICIES}
    if d["status"] != "ok":
        if stats["raw"]["valid"] or not all(
            stats[k]["generation_rejected"] for k in POLICIES
        ):
            raise ValueError("Rejection credited")
        return {"family": "rejected", "reference": 0, "by": default}
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    truth = proof["initial"]["ops"]
    cat = family(truth)
    eligible = bool(stats["raw"]["complete"] and cat == "other")
    if eligible and len(truth) != len(p.stitches):
        raise ValueError("Incomplete truth")
    result = {"family": cat, "reference": 0, "by": default}
    if eligible:
        ref, witness = solve(p, truth)
        result.update(reference=ref["feasible"], witness=witness)
    for k in POLICIES:
        ops = expand(obj, rules[k])
        v = local(p, truth, ops)
        if eligible and result["reference"]:
            joint, witness = solve(p, merge(truth, ops))
            v.update(feasible=joint["feasible"], witness=witness)
        else:
            v.update(feasible=0)
        result["by"][k] = v
    if len({result["by"][k]["eligible"] for k in POLICIES[1:]}) != 1:
        raise ValueError("Changed donors")
    return result


def case(ref, src, old, small, target):
    truth = reference(ref)
    row = {"checks": {}, "proof": {}, "diag": {}}
    for arm in ARMS:
        entry = src[arm]
        d = entry["drawing"]
        exact = int(
            d["status"] == "ok" and contour_key(*structure(d["geometry"])) == target
        )
        # Use the frozen three-policy assessor twice with equality as a replay check.
        stats, proof = {}, {}
        for a, b in (("program_fixed", "program"), ARMS):
            names = {"equal": "equal", "measured": a, "program": b}
            r, t = evaluate(
                ref,
                target,
                truth,
                {
                    "drawing": d,
                    "solutions": {k: entry["solutions"][v] for k, v in names.items()},
                },
                exact,
            )
            for m, v in (("raw", "raw"), *names.items()):
                if v in stats and stats[v] != r[m]:
                    raise ValueError("Non-repeatable check")
                stats[v] = r[m]
            for m, v in (("initial", "initial"), *names.items()):
                proof[v] = t[m]
        if arm == "independent" and not small:
            for key in ("raw", "equal", "program"):
                if stats[key] != old["checks"]["direct"][key]:
                    raise ValueError("Independent scores changed")
        row["checks"][arm] = stats
        row["proof"][arm] = proof
        row["diag"][arm] = diagnose(d, src["rules"], stats, proof)
    return row


def summarize(rows):
    table, contrasts = [], []
    for tag, g in groups(rows):
        for m in ARMS:
            raw = aggregate([r["checks"][m]["raw"] for r in g], RAW)
            subset = [
                r
                for r in g
                if r["diag"][m]["family"] == "other"
                and r["checks"][m]["raw"]["complete"]
            ]
            for k in POLICIES:
                diag = [r["diag"][m]["by"][k] for r in g]
                n = sum(v["eligible"] for v in diag)
                table.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "drawing": m,
                        "policy": k,
                        **{"raw_" + a: b for a, b in raw.items()},
                        **aggregate([r["checks"][m][k] for r in g], FIELDS),
                        "other_complete": len(subset),
                        "other_reference": sum(
                            r["diag"][m]["reference"] for r in subset
                        ),
                        "other_joint": sum(v["feasible"] for v in diag),
                        "other_verified": sum(
                            r["checks"][m][k]["verified"] for r in subset
                        ),
                        "other_matched": sum(v["gathers"] for v in diag),
                        "other_donor": n,
                        "within": sum(v["within"] for v in diag),
                        "mae_um": round(sum(v["error_um"] for v in diag) / n)
                        if n
                        else "",
                    }
                )
        for a, b, c, d in TESTS:
            delta = np.array(
                [
                    [r["checks"][a][b][k] - r["checks"][c][d][k] for k in METRICS]
                    for r in g
                ]
            )
            delta = delta.astype(float)
            for j, k in enumerate(METRICS):
                if k.endswith("_ppm"):
                    delta[:, j] /= 1e6
            for k, z, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                v = effect(tag, a, c, k, z, ci)
                contrasts.append({**v, "rule": b, "baseline": d})
    return {"summary.csv": table, "contrasts.csv": contrasts}


def run(paired, refs, pred, baseline, out, first):
    part = "first" if first else "all"
    meta = read(pred / "protocol.json")
    files = sealed(pred, part)
    prev, old = inputs(baseline, "all", "grade_transfer_vertex")
    n = 8 if first else 500
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(files) != n
        or (meta["small"] and not first)
        or meta["code"] != digest(Path(__file__).with_name("predict_receiver.py"))
        or meta["helpers"] != helpers()
        or meta["paired"] != digest(paired / "paired.json")
        or prev["refs"] != digest(refs)
    ):
        raise ValueError("Unpaired grade")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **score_helpers(),
                **signature(
                    (
                        "predict_receiver",
                        "audit_direct_feasibility",
                        "audit_gather_conflicts",
                        "probe_free_boundary",
                        "minimum_seam_radius",
                        "compare_vertex_transfer",
                        "score_anonymous",
                        "grade_port_stream",
                        "grade_stitch_vertex",
                        "free_boundary_lengths",
                        "draw_port_stream",
                    )
                ),
            },
            "input": digest(pred / part / "done.json"),
            "baseline": digest(baseline / "all/done.json"),
            "refs": digest(refs),
            "checks": {
                f: digest(Path("sewable/eval") / f)
                for f in ("metrics.py", "sewability.py")
            },
        },
    )
    stamp = digest(out / "protocol.json")
    train, library = inventory(paired, False)
    rows = []
    seals = {}
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        src = checked(pred, files, i)
        prior = checked(baseline, old, i)
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        unseen = int(target not in library)
        if (
            ref["design_id"] in train
            or prior["unseen"] != unseen
            or prior["input"] != src["prev"]
        ):
            raise ValueError("Contamination or mismatch")
        f = out / f"case_{i:03d}.json"
        if not f.exists():
            r = case(ref, src, prior, meta["small"], target)
            record_json(
                f,
                json.loads(
                    compact(
                        {
                            "source": stamp,
                            "rank": i,
                            "input": files[f.name],
                            "unseen": unseen,
                            **r,
                        }
                    )
                ),
            )
        row = read(f)
        if (
            row["source"] != stamp
            or row["rank"] != i
            or row["input"] != files[f.name]
            or row["unseen"] != unseen
        ):
            raise ValueError("Wrong cache")
        del row["proof"]
        rows.append(row)
        seals[f.name] = digest(f)
        if i % 25 == 0:
            print(i, flush=True)
    if len(rows) != n:
        raise ValueError("Missing cases")
    finish(out, part, seals, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "refs", "pred", "baseline", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
