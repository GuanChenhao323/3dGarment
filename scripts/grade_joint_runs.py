"""Independent full transfer after beam edits, including a named reference diagnostic."""

import argparse
import json
from pathlib import Path

import numpy as np
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, KEYS, assess, grade
from score_given_incidence import bad
from score_joint_runs import effect
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.eval.metrics import panel_iou_cd
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

ORDERS = ("plain", "joint", "prior", "oracle")
RULES = ("equal", "measured", "program")
BASE = (
    "valid",
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "matched",
    "complete",
    "exact",
    "over",
    "fixed",
    "harmed",
    "cut_directed",
    "t1_fail",
    "stable_cut",
    "verified",
    "exact_verified",
)
EXTRA = ("t2", "strict", "iou_ppm", "f1_ppm", "post_complete", "lost", "reassigned")


def assess_new(ref, d, paths, exact, full, earlier):
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    gt, truth = reference(ref)
    g, info = intent_transfer(p, gt, truth, matching=panel_iou_cd(p, gt))
    ops = matched_ops(g)
    if (
        info["n_declared"]
        or len(ops) != info["n_gt_match"]
        or int(
            contour_key(*structure(d["geometry"]))
            == contour_key(*structure(json.loads(ref["geometry_text"])))
        )
        != exact
    ):
        raise ValueError("Different reference or graph")
    complete = int(len(ops) == len(gt.stitches) == len(p.stitches) > 0)
    tr = {
        "oracle": ops,
        "correspondence": info["per_stitch"],
        "before": sorted(bad(p, ops)),
    }
    issues = failures(p)
    result = {}
    proof = {}
    cache = {}
    for m in RULES:
        ev = paths[m]
        key = compact(ev)
        if key not in cache:
            v, q = assess(p, ev, tr, {"complete": complete}, issues)
            v["exact"] = exact
            if full:
                v.update(dict.fromkeys(FINAL, 0))
            evidence = None
            if v["valid"] and (full or v["cut_directed"]):
                if earlier and m in earlier["proof"]:
                    evidence = earlier["proof"][m]
                else:
                    metrics, details = grade(q, (gt, truth, g), tr, v)
                    evidence = {"metrics": metrics, "details": details}
                s = evidence["metrics"]
                if full:
                    v.update(s)
                v.update(
                    verified=s["verified"],
                    stable_cut=s["stable_cut"],
                    exact_verified=exact * s["verified"],
                )
            cache[key] = (v, evidence)
        result[m], evd = cache[key]
        if evd is not None:
            proof[m] = evd
    return {"results": result, "trace": tr, "proof": proof}


def check(row, gate):
    for arm in ORDERS:
        for m in RULES:
            v = row[arm][m]
            if (
                sum(v[k] for k in KEYS[:4]) != 1
                or v["exact_verified"] != v["exact"] * v["verified"]
                or not 0
                <= v["verified"]
                <= v["stable_cut"]
                <= v["cut_directed"]
                <= v["complete"]
                <= v["valid"]
                or (gate and any(gate[arm][m][k] != v[k] for k in BASE))
            ):
                raise ValueError("Broken endpoint")
    if row["changed"]["oracle"] and (
        row["plain"]["program"]["exact"] or not row["oracle"]["program"]["exact"]
    ):
        raise ValueError("Invalid diagnostic")


def evaluate(ref, candidates, scored, base, free, diag, full, gate):
    if (
        not free["rank"]
        == diag["rank"]
        == candidates["rank"]
        == scored["rank"]
        == base["rank"]
        or scored["unseen"] != base["unseen"]
    ):
        raise ValueError("Changed order")
    selection = dict(plain=0, **free["chosen"], oracle=diag["chosen"]["oracle"])
    if selection["joint"] != scored["selected"]["joint"] or any(
        diag["chosen"][m] != i for m, i in free["chosen"].items()
    ):
        raise ValueError("Different beam pick")
    src = {**free["results"], **diag["results"]}
    row = {
        "rank": base["rank"],
        "unseen": base["unseen"],
        "changed": selection,
        "checks": {},
    }
    for arm, i in selection.items():
        exact = scored["scores"][i]["exact"]
        if not i:
            row[arm] = {m: dict(base[m], exact=exact) for m in RULES}
            continue
        k = str(i)
        if k not in row["checks"]:
            earlier = gate["checks"][k] if gate else None
            row["checks"][k] = assess_new(
                ref, candidates["drawings"][i], src[k]["paths"], exact, full, earlier
            )
        row[arm] = row["checks"][k]["results"]
        if (
            "complete" in scored["scores"][i]
            and row[arm]["program"]["valid"]
            and row[arm]["program"]["complete"] != scored["scores"][i]["complete"]
        ):
            raise ValueError("Different transfer")
    check(row, gate)
    return row


def summarize(rows, full):
    table = []
    tests = []
    keys = BASE + (EXTRA if full else ())
    cols = ("verified", "exact_verified") + (
        ("t2", "strict", "iou_ppm", "f1_ppm") if full else ()
    )
    arms = [(a, "program", a, m) for a in ORDERS for m in ("equal", "measured")] + [
        (a, "program", "plain", "program") for a in ORDERS[1:]
    ]
    sets = list(groups(rows))
    if len(rows) == 500:
        sets.append(("recovered", [x for x in rows if x["changed"]["oracle"]]))
    for tag, g in sets:
        if not g:
            continue
        n = len(g)
        for a in ORDERS:
            for m in RULES:
                v = {k: sum(x[a][m][k] for x in g) for k in keys}
                if full:
                    for k in ("iou_ppm", "f1_ppm"):
                        v[k] = round(v[k] / n)
                table.append(
                    dict(
                        support=tag,
                        n=n,
                        arm=a,
                        rule=m,
                        changed=sum(bool(x["changed"][a]) for x in g),
                        **v,
                    )
                )
        for a, m, b, h in arms:
            delta = np.array(
                [
                    [
                        (r[a][m][k] - r[b][h][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in cols
                    ]
                    for r in g
                ]
            )
            for k, z, bounds in zip(cols, delta.T, interval(delta), strict=True):
                tests.append(
                    dict(**effect(tag, a, b, k, z, bounds), rule=m, baseline=h)
                )
    return table, tests


def run(paired, refs, beam, grade0, baseline, solve, out, first, full):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases = cohort(paired, refs)
    part = "first" if first else "all"
    folders = (
        beam,
        grade0 / "full",
        baseline / "rematch",
        solve / "free",
        solve / "diagnostic",
    )
    seals = [
        beam / "done.json",
        grade0 / "full/all/done.json",
        baseline / "rematch/all/done.json",
        solve / "free" / part / "done.json",
        solve / "diagnostic" / part / "done.json",
    ]
    manifests = [read(v) for v in seals]
    archives = (beam, grade0, baseline, solve / "free", solve / "diagnostic")
    configs = [read(k / "protocol.json") for k in archives]
    if (
        len(cases) != 500
        or any(
            m["source"] != digest(k / "protocol.json")
            for m, k in zip(manifests, archives, strict=True)
        )
        or configs[1]["refs"] != digest(refs)
        or configs[1]["source"] != manifests[0]["source"]
        or configs[2]["code"]
        != digest(Path(__file__).with_name("score_bounded_gathers.py"))
        or configs[3]["reference"]
        or configs[4]["reference"] != digest(seals[1])
        or any(
            c["source"] != digest(seals[0])
            or c["code"] != digest(Path(__file__).with_name("solve_joint_runs.py"))
            or c["helpers"] != signature(c["helpers"])
            for c in configs[3:]
        )
    ):
        raise ValueError("Unpaired archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": digest(paired / "paired.json"),
            "refs": digest(refs),
            "sources": [digest(k / "protocol.json") for k in archives],
            "helpers": signature(
                (
                    "score_given_incidence",
                    "run_free_boundary",
                    "score_joint_runs",
                    "score_stitch_program",
                    "rematch_coupled_images",
                    "stitch_topology",
                    "audit_metric_evidence",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pre = read(out / "gate" / part / "done.json") if full else None
    folder = out / ("full" if full else "gate")
    folder.mkdir(exist_ok=True)
    files = {}
    rows = []
    for i, c in enumerate(cases[:8] if first else cases, 1):
        name = f"case_{i:03d}.json"
        src = [digest(f / name) for f in folders]
        if src != [m["files"][name] for m in manifests]:
            raise ValueError("Changed file")
        gate = None
        if full:
            control = out / "gate" / name
            if pre["source"] != stamp or pre["files"][name] != digest(control):
                raise ValueError("Changed gate")
            gate = read(control)
        path = folder / name
        if not path.exists():
            row = evaluate(c, *(read(f / name) for f in folders), full, gate)
            record_json(path, json.loads(compact(dict(**row, stamp=stamp, source=src))))
        row = read(path)
        if row["rank"] != i or row["stamp"] != stamp or row["source"] != src:
            raise ValueError("Wrong case")
        check(row, gate)
        row.pop("checks")
        rows.append(row)
        files[name] = digest(path)
        if i % 50 == 0:
            print(folder.name, i, flush=True)
    dest = folder / part
    dest.mkdir(exist_ok=True)
    table, tests = summarize(rows, full)
    write(dest / "summary.csv", table)
    write(dest / "contrasts.csv", tests)
    record_json(dest / "done.json", {"source": stamp, "files": files})
    print("complete", folder.name, len(rows), len(table), len(tests), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "beam", "grade0", "baseline", "solve", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--full", action="store_true")
    run(**vars(ap.parse_args()))
