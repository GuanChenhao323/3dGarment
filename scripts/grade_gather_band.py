"""Grade fixed-band projected alternatives and revisit known joint witnesses."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_direct_feasibility import solve
from audit_gather_conflicts import merge
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_gather_band import POLICIES
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, assess, grade, mapping_of
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

ALL = ("center", *POLICIES)


def case(ref, b, t, old, src):
    data = old["checks"]["transfer"]
    base = data["independent"]
    stats = {"center": base}
    proof = {}
    d = t["drawing"]
    orig = t["solutions"]["independent"]
    result = {
        "eligible": src["eligible"],
        "other": old["other"]["transfer"],
        "joint": 0,
        "proof": proof,
        "stats": stats,
        "fallback": src["fallback"],
        "changed": {},
    }
    for k in POLICIES:
        result["changed"][k] = int(src["solutions"][k] != orig)
        if not src["eligible"] and result["changed"][k]:
            raise ValueError("Ineligible change")
    if not src["eligible"] and not result["other"]:
        stats.update({k: base for k in POLICIES})
        return result
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = expand(obj, b["rules"]["independent"])
    tr = as_trace(old["proof"]["transfer"]["initial"])
    if result["other"]:
        joint, w = solve(p, merge(tr["oracle"], ops))
        result["joint"] = joint["feasible"]
        if result["joint"]:
            proof["witness"] = w
    eligible = int(
        any(v[0] == "gather" for v in ops)
        and orig["status"] == "ok"
        and own(p, orig, ops)
    )
    if eligible != result["eligible"]:
        raise ValueError("Changed eligibility")
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    cache = {compact(orig): (base, old["proof"]["transfer"]["independent"])}
    ctx = None
    initial = None
    for k in POLICIES:
        ev = src["solutions"][k]
        key = compact(ev)
        if key not in cache:
            if initial is None:
                initial = failures(p)
            v, q = assess(p, ev, tr, data["raw"], initial)
            if not v["valid"] or any(residual(q, o) > 3 for o in ops):
                raise ValueError("Left predicted tolerance")
            v.update(dict.fromkeys(FINAL, 0))
            if ctx is None:
                ctx = mapping_of(p, ref, tr)
            gr, detail = grade(q, ctx, tr, v)
            v.update(gr, exact_verified=exact * gr["verified"])
            check(v, data["raw"], exact)
            cache[key] = v, detail
        stats[k], proof[k] = cache[key]
    return result


def own(p, ev, ops):
    q = restore(p, **ev["step"])
    return all(residual(q, o) <= 3 for o in ops)


def summarize(rows):
    totals = []
    tests = []
    for tag, g in groups(rows):
        for m in ALL:
            total = {
                "support": tag,
                "n": len(g),
                "method": m,
                **aggregate([r["stats"][m] for r in g], FIELDS),
                "eligible": sum(r["eligible"] for r in g),
                "changed": sum(r["changed"].get(m, 0) for r in g),
                "fallback": sum(r["fallback"].get(m, 0) for r in g),
                "other": sum(r["other"] for r in g),
                "other_verified": sum(
                    r["other"] * r["stats"][m]["verified"] for r in g
                ),
                "joint": sum(r["joint"] for r in g),
                "joint_eligible": sum(r["joint"] * r["eligible"] for r in g),
                "joint_over": sum(r["joint"] * r["stats"][m]["over"] for r in g),
                "joint_verified": sum(
                    r["joint"] * r["stats"][m]["verified"] for r in g
                ),
            }
            if (
                tag == "total"
                and len(g) == 500
                and (total["joint"], total["other"], total["joint_eligible"])
                != (2, 58, 2)
            ):
                raise ValueError("Different joint subset")
            totals.append(total)
            if m == "center":
                continue
            keys = (*METRICS, "over")
            delta = np.array(
                [
                    [
                        (r["stats"][m][j] - r["stats"]["center"][j])
                        / (1e6 if j.endswith("_ppm") else 1)
                        for j in keys
                    ]
                    for r in g
                ]
            )
            for j, v, ci in zip(keys, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, m, "center", j, v, ci))
    return {"summary.csv": totals, "pairs.csv": tests}


def grade_one(task):
    ref, base, t, old, src, f, meta = task
    if not f.exists():
        r = case(ref, base, t, old, src)
        record_json(f, json.loads(compact({**meta, **r})))
    row = read(f)
    if any(row[k] != v for k, v in meta.items()):
        raise ValueError("Changed input")
    del row["proof"]
    return row, f.name, digest(f)


def run(paired, refs, base, transport, baseline, pred, out, first, workers):
    part = "first" if first else "all"
    n = 8 if first else 500
    bm, bf = prior(base)
    gm, gf = inputs(baseline, "all", "grade_transport_span")
    tm, tf = inputs(transport, "all", "transport_gather_span")
    pm, pf = inputs(pred, part, "predict_gather_band")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(pf) != n
        or gm["refs"] != digest(refs)
        or not bm["paired"] == digest(paired / "paired.json")
        or not gm["input"] == pm["transport"] == digest(transport / "protocol.json")
        or not tm["base"] == pm["base"] == digest(base / "all/done.json")
        or read(pred / ("input_" + part + ".json"))["input"]
        != digest(transport / part / "done.json")
        or any(digest(Path("sewable/eval") / k) != h for k, h in gm["checks"].items())
    ):
        raise ValueError("Wrong inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    (
                        "predict_gather_band",
                        "grade_receiver",
                        "audit_direct_feasibility",
                        "audit_gather_conflicts",
                        "free_boundary_lengths",
                        "grade_transport_span",
                        "grade_inverse_gather",
                        "grade_port_stream",
                        "score_joint_runs",
                        "summarize_visual_mates",
                    )
                ),
            },
            "pred": digest(pred / "protocol.json"),
            "baseline": digest(baseline / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        src = checked(pred, pf, i)
        old = checked(baseline, gf, i)
        t = checked(transport, tf, i)
        if t["base"] != bf[f.name] or not src["input"] == old["input"] == tf[f.name]:
            raise ValueError("Changed input drawing")
        tasks.append(
            (
                ref,
                checked(base, bf, i),
                t,
                old,
                src,
                f,
                {
                    "rank": i,
                    "source": stamp,
                    "input": pf[f.name],
                    "unseen": old["unseen"],
                },
            )
        )
    files = {}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (row, name, h) in enumerate(pool.map(grade_one, tasks), 1):
            files[name] = h
            rows.append(row)
            if i % 50 == 0:
                print(i, flush=True)
    if len(files) != n:
        raise ValueError("Lost designs")
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "transport", "baseline", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)

    run(**vars(ap.parse_args()))
