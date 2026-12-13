"""Adjudicate posterior projections on unchanged generated median declarations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_contrast_transfer import observe
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from gather_regret import MODES
from grade_direct_control import aggregate
from grade_gather_contrast import FIELDS_COMPARE
from grade_port_stream import FIELDS, check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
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

ARMS = ("median", *MODES)
TESTS = tuple((m, "median") for m in MODES) + (
    ("regret", "expected"),
    ("regret", "half"),
)
LOCAL = (
    "eligible",
    "request",
    "solved",
    "both",
    "nonmodal_gain",
    "nonmodal_loss",
    "donors",
    "donor_um",
    "absolute_um",
    "shrunk",
    "ref_gain",
    "ref_loss",
    "excess_um",
    "median_fail",
    "other_verified",
    "valid_donors",
)


def compare(p, q, truth, ops, original, focus):
    new = observe(p, q, truth, ops)
    old = {v[0] for v in focus if v[3]}
    now = {v[0] for v in new if v[3]}
    if [(x[0], x[1]) for x in focus] != [(x[0], x[1]) for x in new]:
        raise ValueError("Changed request")
    addresses = [tuple(t[1]) for t in ops if t[0] == "gather"]
    result = dict.fromkeys(LOCAL, 0)
    result.update(
        eligible=len(new),
        request=sum(v[1] for v in new),
        solved=len(now),
        both=sum(v[1] * v[3] for v in new),
        nonmodal_gain=len(now - old),
        nonmodal_loss=len(old - now),
        donors=len(addresses),
    )
    if q is None:
        return result
    delta = [q.edge(k).length() - p.edge(k).length() for k in addresses]
    vals = [residual(q, t) for t in truth]
    post = {i for i, r in enumerate(vals) if r <= 3}
    result.update(
        valid_donors=len(delta),
        donor_um=round(1000 * sum(delta)),
        absolute_um=round(1000 * sum(abs(v) for v in delta)),
        shrunk=sum(int(v < -1e-5) for v in delta),
        ref_gain=len(post - original),
        ref_loss=len(original - post),
        excess_um=round(1000 * sum(max(v - 3, 0) for v in vals)),
        median_fail=sum(int(residual(q, t) > 3) for t in ops),
    )
    return result


def case(ref, base, old, law, last, src):
    d = base["independent"]["drawing"]
    raw = last["stats"]["raw"]
    median = last["stats"]["median"]
    entry = {
        "stats": {"median": median},
        "local": {},
        "proof": {},
        "other": last["other"],
    }
    if d["status"] != "ok":
        if (
            raw["valid"]
            or not median["generation_rejected"]
            or any(
                v["status"] != "generation_rejected" for v in src["solutions"].values()
            )
        ):
            raise ValueError("Lost rejection")
        for m in ARMS:
            entry["stats"][m] = median
            entry["local"][m] = dict.fromkeys(LOCAL, 0)
        return entry
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    tr = as_trace(old["proof"]["independent"]["initial"])
    truth = tr["oracle"]
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    ops = expand(obj, law["rules"]["median"])
    orig = law["solutions"]["median"]
    q0 = restore(p, **orig["step"])
    before = {i for i, t in enumerate(truth) if residual(q0, t) <= 3}
    focus = observe(p, q0, truth, ops)
    if (
        len(truth) - len(before) != median["over"]
        or len(focus) != last["diag"]["median"]["eligible"]
        or sum(v[1] for v in focus) != last["diag"]["median"]["within"]
    ):
        raise ValueError("Changed baseline")
    cache = {compact(orig): (median, last["proof"]["median"], q0)}
    ctx = None
    initial = None
    for m in ARMS:
        ev = orig if m == "median" else src["solutions"][m]
        key = compact(ev)
        if key not in cache:
            if initial is None:
                initial = failures(p)
            stat, q = assess(p, ev, tr, raw, initial)
            stat.update(dict.fromkeys(FINAL, 0))
            proof = None
            if stat["valid"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                values, proof = grade(q, ctx, tr, stat)
                stat.update(values, exact_verified=exact * values["verified"])
            cache[key] = stat, proof, q
        stat, proof, q = cache[key]
        check(stat, raw, exact)
        a = compare(p, q, truth, ops, before, focus)
        if (
            q is not None
            and median["over"] - stat["over"] != a["ref_gain"] - a["ref_loss"]
        ):
            raise ValueError("Changed reference transitions")
        a["other_verified"] = last["other"] * stat["verified"]
        entry["stats"][m] = stat
        entry["local"][m] = a
        entry["proof"][m] = proof
    return entry


def summarize(rows):
    summary = []
    costs = []
    pairs = []
    for tag, g in groups(rows):
        for m in ARMS:
            meta = {"support": tag, "n": len(g), "method": m}
            totals = {k: sum(v["local"][m][k] for v in g) for k in LOCAL}
            if len(g) == 500 and (
                totals["donors"],
                totals["eligible"],
                totals["request"],
            ) != (2408, 711, 158):
                raise ValueError("Changed local denominator")
            summary.append(
                {
                    **meta,
                    **aggregate([v["stats"][m] for v in g], FIELDS),
                    "other_complete": sum(v["other"] for v in g),
                    "other_verified": totals["other_verified"],
                }
            )
            costs.append({**meta, **totals})
        for m, c in TESTS:
            keys = FIELDS_COMPARE + (
                "solved",
                "both",
                "donor_um",
                "absolute_um",
                "excess_um",
                "median_fail",
            )
            vals = np.array(
                [
                    [
                        v[kind][m][k] - v[kind][c][k]
                        for k in keys
                        for kind in ["local" if k in LOCAL else "stats"]
                    ]
                    for v in g
                ],
                float,
            )
            for j, k in enumerate(keys):
                if k.endswith("_ppm"):
                    vals[:, j] /= 1e6
                elif k.endswith("_um"):
                    vals[:, j] /= 1000
            for k, z, ci in zip(keys, vals.T, interval(vals), strict=True):
                pairs.append(effect(tag, m, c, k.replace("_um", "_mm"), z, ci))
    return {"summary.csv": summary, "local.csv": costs, "pairs.csv": pairs}


def task(args):
    f, meta, *data = args
    if not f.exists():
        record_json(f, {**meta, **case(*data)})
    row = read(f)
    if any(row[k] != v for k, v in meta.items()):
        raise ValueError("Different case")
    del row["proof"]
    return row, f.name, digest(f)


def run(paired, refs, base, baseline, law, previous, pred, out, first, workers):
    part = "first" if first else "all"
    n = 8 if first else 500
    _, bf = prior(base)
    gm, gf = inputs(baseline, "all", "grade_receiver")
    lm, lf = inputs(law, part, "predict_inverse_gather")
    cm, cf = inputs(previous, part, "grade_inverse_gather")
    pm, pf = inputs(pred, part, "predict_gather_regret")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or gm["refs"] != digest(refs)
        or not cm["pred"] == pm["law"] == digest(law / "protocol.json")
        or cm["baseline"] != digest(baseline / "all/done.json")
        or lm["paired"] != digest(paired / "paired.json")
        or any(digest(Path("sewable/eval") / k) != v for k, v in cm["checks"].items())
        or len(pf) != n
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_inverse_gather",
                    "audit_contrast_transfer",
                    "predict_gather_regret",
                    "gather_regret",
                    "run_free_boundary",
                    "grade_gather_contrast",
                    "grade_port_stream",
                    "summarize_visual_mates",
                    "score_joint_runs",
                )
            ),
            "pred": digest(pred / "protocol.json"),
            "previous": digest(previous / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "input": digest(pred / part / "done.json"),
            "previous": digest(previous / part / "done.json"),
        },
    )
    jobs = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        path = out / f"case_{i:03d}.json"
        k = path.name
        d, old, l, c, s = [
            checked(root, seal, i)
            for root, seal in (
                (base, bf),
                (baseline, gf),
                (law, lf),
                (previous, cf),
                (pred, pf),
            )
        ]
        if (
            not old["input"] == l["base"] == s["base"] == bf[k]
            or not c["input"] == s["input"] == lf[k]
            or c["unseen"] != old["unseen"]
        ):
            raise ValueError("Unpaired design")
        meta = {
            "rank": i,
            "source": stamp,
            "unseen": c["unseen"],
            "input": pf[k],
            "previous": cf[k],
        }
        jobs.append((path, meta, ref, d, old, l, c, s))
    files = {}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (row, k, h) in enumerate(pool.map(task, jobs), 1):
            rows.append(row)
            files[k] = h
            if i % 50 == 0:
                print(i, flush=True)
    if len(files) != n:
        raise ValueError("Lost design")
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "baseline", "law", "previous", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    run(**vars(ap.parse_args()))
