"""Rematch projected contours, retaining the initial transfer for independent T2 grading."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit
from replay_t2_sources import read_inputs
from score_coupled_images import cohort, displacement
from score_stitch_program import checked, matched_ops, parse_output, reference
from seam_fragments import signature
from shared_lengths import materialize
from solve_local_seam_graph import residual
from solve_shared_lengths import MODES, control, groups
from summarize_visual_mates import interval, write

from sewable.eval.metrics import panel_iou_cd
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

SOLVERS = ("original", "shared")
FIELDS = (
    "valid",
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "no_match",
    "matched",
    "complete",
    "over",
    "fixed",
    "harmed",
    "directed",
    "t1_fail",
    "t2",
    "strict",
    "stable_cut",
    "verified",
    "post_complete",
    "lost",
    "reassigned",
    "gained",
    "iou_ppm",
    "f1_ppm",
    "cd_um",
)
METRICS = (
    "over",
    "harmed",
    "t1_fail",
    "directed",
    "t2",
    "strict",
    "stable_cut",
    "verified",
    "iou_ppm",
    "f1_ppm",
)
COMPARE = [("shared", m, "original", m) for m in MODES] + [
    ("shared", "visual_program", "shared", m) for m in MODES if m != "visual_program"
]


def replay(i, d, src, solved, ref):
    if (
        not i == d["rank"] == src["rank"] == solved["rank"]
        or src["unseen"] != solved["unseen"]
    ):
        raise ValueError("Changed order")
    baseline = src["legal"]["program"]
    row = {
        "rank": i,
        "unseen": src["unseen"],
        "paths": {},
        "original": {},
        "shared": {},
    }
    for m in MODES:
        v = baseline[m]
        row["original"][m] = {
            k: v[k] if k != "verified" else v["stable_cut"] * v["t2"] for k in FIELDS
        }
        row["shared"][m] = {k: solved[m].get(k, 0) for k in FIELDS}
    if d["status"] != "ok":
        if any(row[a][m]["valid"] for a in SOLVERS for m in MODES):
            raise ValueError("Unexplained failure")
        return row
    gt, truth = reference(ref)
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    tr = control(src)
    g, info = intent_transfer(p, gt, truth, matching=panel_iou_cd(p, gt))
    ops = matched_ops(g)
    if (
        compact(ops) != compact(tr["oracle"])
        or info["n_declared"]
        or info["per_stitch"] != tr["correspondence"]
    ):
        raise ValueError("Inconsistent independent reference")
    keys = {pair(s.a, s.b) for s in p.stitches}
    complete = int(len(ops) == len(gt.stitches) == len(keys) > 0)
    cache = {}
    for m in MODES:
        dest = row["shared"][m]
        if not dest["valid"]:
            continue
        archive = solved["paths"][m]
        step = archive["step"]
        sig = compact(step) if step["factor"] else "zero"
        if sig not in cache:
            q = materialize(p, **step)
            if displacement(p, q) > 10.00001:
                raise ValueError("Budget exceeded")
            bad = [j for j, t in enumerate(ops) if residual(q, t) > 3]
            report, _, checked_keys = checked(q, g)
            t2 = int(bool(ops) and keys == checked_keys and t2_from_report(report))
            t1 = int(report["summary"]["T1"]["status"] == "fail")
            stat, ev = audit(q, gt, truth, tr["correspondence"])
            stable = int(
                complete
                and not bad
                and stat["post_directed"]
                and stat["same_match"] == len(ops)
                and not t1
            )
            updated = dict(
                t2=t2,
                strict=t2 * complete,
                stable_cut=stable,
                verified=t2 * stable,
                **{
                    k: stat[k]
                    for k in (
                        "post_complete",
                        "lost",
                        "reassigned",
                        "gained",
                        "iou_ppm",
                        "f1_ppm",
                        "cd_um",
                    )
                },
            )
            cache[sig] = (bad, t1, updated, ev)
        bad, t1, updated, ev = cache[sig]
        if (
            bad != archive["bad"]
            or dest["t1_fail"] != t1
            or dest["complete"] != complete
            or dest["matched"] != len(ops)
            or dest["directed"] != int(complete and not bad)
        ):
            raise ValueError("Changed grading")
        dest.update(updated)
        row["paths"][m] = ev
    return row


def summarize(rows):
    totals = []
    effects = []
    for tag, g in groups(rows):
        n = len(g)
        for solver in SOLVERS:
            for m in MODES:
                t = {k: sum(r[solver][m][k] for r in g) for k in FIELDS}
                if sum(t[k] for k in FIELDS[:4]) != n:
                    raise ValueError("Missing failure")
                for k in ("iou_ppm", "f1_ppm"):
                    t[k] = round(t[k] / n)
                t["cd_um"] = round(t["cd_um"] / t["valid"]) if t["valid"] else ""
                totals.append(dict(support=tag, n=n, solver=solver, method=m, **t))
        for a, m, b, v in COMPARE:
            delta = np.array(
                [
                    [
                        (r[a][m][k] - r[b][v][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in g
                ]
            )
            for k, z, (avg, lo, hi) in zip(
                METRICS, delta.T, interval(delta), strict=True
            ):
                effects.append(
                    {
                        "support": tag,
                        "n": n,
                        "solver": a,
                        "method": m,
                        "control": b,
                        "baseline": v,
                        "metric": k,
                        "higher": int((z > 0).sum()),
                        "lower": int((z < 0).sum()),
                        "tied": int((z == 0).sum()),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return totals, effects


def run(paired, refs, pred, grade, solved, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    tables, n = read_inputs("serial", pred, grade, first)
    cases = cohort(paired, refs)
    meta = read(solved / "protocol.json")
    old = read(grade / "protocol.json")
    subset = "first" if first else "all"
    seal = read(solved / subset / "done.json")
    if (
        n != (8 if first else 500)
        or old["refs"] != digest(refs)
        or old["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or old["transfer"] != digest(Path("sewable/eval/sewability.py"))
        or read(pred / "protocol.json")["paired"] != digest(paired / "paired.json")
        or meta["source"] != digest(pred / "protocol.json")
        or meta["grade"] != digest(grade / "protocol.json")
        or meta["code"] != digest(Path(__file__).with_name("solve_shared_lengths.py"))
        or meta["helpers"] != signature(meta["helpers"].keys())
        or meta["geometry"] != digest(Path("sewable/core/geometry.py"))
        or seal["source"] != digest(solved / "protocol.json")
        or len(seal["files"]) != n
    ):
        raise ValueError("Changed study")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": seal["source"],
            "refs": digest(refs),
            "helpers": signature(
                (
                    "rematch_coupled_images",
                    "score_coupled_images",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    rows = []
    for i, (d, _) in enumerate(tables["program"][:n], 1):
        name = f"case_{i:03d}.json"
        path = out / name
        source = solved / name
        rec = read(source)
        if digest(source) != seal["files"][name] or rec["source"] != digest(
            grade / name
        ):
            raise ValueError("Changed replay")
        if not path.exists():
            row = replay(i, d, read(grade / name), rec, cases[i - 1])
            row["source"] = seal["files"][name]
            record_json(path, json.loads(compact(row)))
        row = read(path)
        if (
            row["source"] != seal["files"][name]
            or row["rank"] != i
            or row["unseen"] != rec["unseen"]
        ):
            raise ValueError("Resume mismatch")
        row.pop("paths")
        rows.append(row)
        if i % 10 == 0:
            print(i, flush=True)
    a, b = summarize(rows)
    folder = out / subset
    folder.mkdir(exist_ok=True)
    write(folder / "summary.csv", a)
    write(folder / "contrasts.csv", b)
    print("complete", n, len(a), len(b), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "grade", "solved", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
