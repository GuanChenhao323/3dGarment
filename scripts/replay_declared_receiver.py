"""Privileged counterfactuals on frozen drawings. Never provide labels to the generator."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from audit_direct_feasibility import solve
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import family, finish
from draw_port_stream import checked
from free_pair_readout import project
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, assess, grade, mapping_of
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

STEPS = ("independent", "amount", "gather", "declared")
TESTS = [
    ("declared", "independent"),
    ("gather", "independent"),
    *zip(STEPS[1:], STEPS[:-1], strict=True),
]


def policies(predicted, truth):
    """Keep unmatched operations. Preserve orientation of unchanged equalities."""
    ref = {pair(*op[1:3]): op for op in truth}
    gen = {pair(*op[1:3]): op for op in predicted}
    if len(ref) != len(truth) or len(gen) != len(predicted) or not set(ref) <= set(gen):
        raise ValueError("Incorrect mapping")
    result = {m: [] for m in STEPS}
    for k, q in sorted(gen.items()):
        t = ref.get(k)
        amount = gather = declared = q
        if t is not None:
            if q[0] == t[0] == "gather" and tuple(t[1]) == tuple(q[1]):
                amount = t
            equality = q if q[0] == "seam_equal" else ["seam_equal", *k]
            gather = t if t[0] == "gather" else equality
            declared = t if t[0] != "seam_equal" else equality
        for m, v in zip(STEPS, (q, amount, gather, declared), strict=True):
            result[m].append(v)
    for m, ops in result.items():
        if all(op[0] == "seam_equal" for op in ops):
            result[m] = [["seam_equal", *k] for k in sorted(gen)]
    return result


def compareops(a, b):
    if pair(*a[1:3]) != pair(*b[1:3]):
        raise ValueError("Changed addresses")
    return a[0] == b[0] == "seam_equal" or compact(a) == compact(b)


def evaluate(ref, base, old):
    entry = base["independent"]
    stats = old["checks"]["independent"]
    d = entry["drawing"]
    raw = stats["raw"]
    r = {
        "raw": raw,
        "scores": {"independent": stats["independent"]},
        "proof": {},
        "solutions": {},
        "family": "rejected",
        "reference": 0,
        "cut_witness": 0,
        "changed": dict.fromkeys(STEPS, 0),
    }
    if d["status"] != "ok":
        if raw["valid"] or not stats["independent"]["generation_rejected"]:
            raise ValueError("Rejection mismatch")
        r["scores"] = dict.fromkeys(STEPS, stats["independent"])
        return r
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    proof = old["proof"]["independent"]
    tr = as_trace(proof["initial"])
    truth = tr["oracle"]
    r["family"] = family(truth)
    if len(truth) != raw["matched"]:
        raise ValueError("Different transfer")
    if raw["complete"]:
        if len(truth) != len(p.stitches):
            raise ValueError("Missing references")
        result, r["witness"] = solve(p, truth)
        r.update(reference=result["feasible"], cut_witness=result["cut"])
        if (
            r["family"] == "other"
            and r["reference"] != old["diag"]["independent"]["reference"]
        ):
            raise ValueError("Changed feasibility")
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    plans = policies(expand(obj, base["rules"]["independent"]), truth)
    predicted = plans["independent"]
    cache = {}
    for m in ("equal", "program", "program_fixed", "independent"):
        key = compact(entry["solutions"][m])
        cache[key] = (stats[m], proof[m])
    delta = {}
    for m in STEPS[1:]:
        count = sum(
            not compareops(a, b) for a, b in zip(predicted, plans[m], strict=True)
        )
        r["changed"][m] = count
        if count:
            delta[m] = plans[m]
    solved = project(delta, p)
    ctx = None
    for m in STEPS[1:]:
        ev = solved.get(m, entry["solutions"]["independent"])
        key = compact(ev)
        if key not in cache:
            v, q = assess(p, ev, tr, raw, failures(p))
            v.update(dict.fromkeys(FINAL, 0))
            detail = None
            if v["valid"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                z, detail = grade(q, ctx, tr, v)
                v.update(z, exact_verified=exact * z["verified"])
            cache[key] = (v, detail)
        r["scores"][m], r["proof"][m] = cache[key]
        r["solutions"][m] = ev
        check(r["scores"][m], raw, exact)
    if any(v["verified"] > r["reference"] for v in r["scores"].values()):
        raise ValueError("A verified design contradicts the reference bound")
    return r


def summarize(rows):
    table, tests = [], []
    for tag, g in groups(rows):
        for key, h in (
            ("all", g),
            ("complete", [r for r in g if r["raw"]["complete"]]),
            (
                "other",
                [r for r in g if r["raw"]["complete"] and r["family"] == "other"],
            ),
        ):
            if not h:
                continue
            for m in STEPS:
                table.append(
                    {
                        "support": tag,
                        "subset": key,
                        "method": m,
                        "n": len(h),
                        "reference": sum(r["reference"] for r in h),
                        "cut_witness": sum(r["cut_witness"] for r in h),
                        "changed": sum(r["changed"][m] > 0 for r in h),
                        "replaced": sum(r["changed"][m] for r in h),
                        **aggregate([r["scores"][m] for r in h], FIELDS),
                    }
                )
        for a, b in TESTS:
            fields = (*METRICS, "over", "fixed", "harmed")
            delta = np.array(
                [[r["scores"][a][k] - r["scores"][b][k] for k in fields] for r in g],
                float,
            )
            for j, k in enumerate(fields):
                if k.endswith("_ppm"):
                    delta[:, j] /= 1e6
            for k, z, ci in zip(fields, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, k, z, ci))
    return {"summary.csv": table, "contrasts.csv": tests}


def grade_one(task):
    ref, base, old, out, stamp, h, oh = task
    i = base["rank"]
    f = out / f"case_{i:03d}.json"
    source = {
        "rank": i,
        "source": stamp,
        "drawing": h,
        "grade": oh,
        "unseen": old["unseen"],
    }
    if not f.exists():
        r = evaluate(ref, base, old)
        record_json(f, json.loads(compact({**source, **r})))
    row = read(f)
    if any(row[k] != v for k, v in source.items()):
        raise ValueError("Stale case")
    return (
        {
            k: row[k]
            for k in (
                "rank",
                "unseen",
                "raw",
                "scores",
                "family",
                "reference",
                "cut_witness",
                "changed",
            )
        },
        f.name,
        digest(f),
    )


def run(paired, refs, base, baseline, out, first, workers):
    b, bf = prior(base)
    old, gf = inputs(baseline, "all", "grade_receiver")
    checks = {
        f: digest(Path("sewable/eval") / f) for f in ("metrics.py", "sewability.py")
    }
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or b["paired"] != digest(paired / "paired.json")
        or old["refs"] != digest(refs)
        or old["checks"] != checks
        or old["input"] != digest(base / "protocol.json")
        or read(baseline / "input_all.json")
        != {
            "source": digest(baseline / "protocol.json"),
            "input": digest(base / "all/done.json"),
        }
    ):
        raise ValueError("Wrong baseline")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **old["helpers"],
                **signature(
                    (
                        "predict_inverse_gather",
                        "free_pair_readout",
                        "score_joint_runs",
                        "solve_shared_lengths",
                        "summarize_visual_mates",
                    )
                ),
            },
            "privileged": "reference matched before projection",
            "base": digest(base / "all/done.json"),
            "baseline": digest(baseline / "all/done.json"),
            "checks": checks,
        },
    )
    stamp = digest(out / "protocol.json")
    n = 8 if first else 500
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        old_row = checked(baseline, gf, i)
        if old_row["input"] != bf[name]:
            raise ValueError("Wrong drawing")
        tasks.append(
            (ref, checked(base, bf, i), old_row, out, stamp, bf[name], gf[name])
        )
    rows = []
    seals = {}
    with (
        ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    ) as pool:
        for i, (row, name, h) in enumerate(
            (pool.map if pool else map)(grade_one, tasks), 1
        ):
            rows.append(row)
            seals[name] = h
            if i % 50 == 0:
                print(i, flush=True)
    if len(seals) != n:
        raise ValueError("Lost designs")
    finish(out, "first" if first else "all", seals, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "refs", "base", "baseline", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    run(**vars(ap.parse_args()))
