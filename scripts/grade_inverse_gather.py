"""Compare decisions at fixed geometry, including unmatched and rejected designs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from audit_direct_feasibility import correct_amount, solve
from audit_gather_conflicts import merge
from compare_vertex_transfer import inputs
from direct_gather_mode import family, finish
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, RAW, check
from grade_receiver import local
from grade_stitch_vertex import as_trace, sealed
from guard_cut_geometry import failures
from predict_inverse_gather import helpers, prior
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, assess, grade, mapping_of
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_inverse_gather import POLICIES, choose

from sewable.gen.stitch_program import compact, expand

OLD = ("equal", "program_fixed", "program", "independent")
ALL = OLD + POLICIES
TESTS = [("window", "median")] + [(m, k) for m in POLICIES for k in OLD]
EXTRA = ("over", "fixed", "harmed")
LOCAL = (
    "eligible",
    "within",
    "error_um",
    "reference",
    "corrected",
    "joint",
    "one_more",
    "other_verified",
)


def replay(p, obj, codes, src):
    indexes = [i for i, c in enumerate(codes) if c]
    if indexes != [t["index"] for t in src["trace"]]:
        raise ValueError("Changed predictions")
    for m in POLICIES:
        if len(codes) != len(src["rules"][m]):
            raise ValueError("Missing pair")
        if any(not c and q for c, q in zip(codes, src["rules"][m], strict=True)):
            raise ValueError("Invented gather")
    for t in src["trace"]:
        i = t["index"]
        side = codes[i][1]
        length = float(p.edge(tuple(obj["stitches"][i][side])).length())
        if side != t["side"] or t["donor_mm"] != length:
            raise ValueError("Wrong donor")
        for m, r in choose(t["weights"], length).items():
            if src["rules"][m][i] != ["gather", side, r]:
                raise ValueError("Decision changed")


def relax(p, truth, ops):
    """Privileged diagnostic on a fixed list of matched operations."""
    fixed = correct_amount(ops, truth)
    upper, w = solve(p, merge(truth, fixed))
    result = {"corrected": upper["feasible"], "joint": 0, "one_more": 0}
    proof = {"corrected": w}
    if not upper["feasible"]:
        return result, proof
    ok, w = solve(p, merge(truth, ops))
    proof["joint"] = w
    if ok["feasible"]:
        result["joint"] = 1
        return result, proof
    for j, (a, b) in enumerate(zip(ops, fixed, strict=True)):
        if a == b:
            continue
        single, w = solve(p, merge(truth, ops[:j] + [b] + ops[j + 1 :]))
        if single["feasible"]:
            result["one_more"] = 1
            proof.update(index=j, single=w)
            break
    return result, proof


def same_roles(lists):
    # A wrong-side or false gather keeps its policy-specific magnitude even after
    # correcting all true donors. The resulting feasibility can therefore change.
    identities = {tuple(tuple(c[:2]) if c else () for c in codes) for codes in lists}
    if len(identities) != 1:
        raise ValueError("Changed side or type")


def case(ref, base, old, src):
    entry = base["independent"]
    d = entry["drawing"]
    prior_scores = old["checks"]["independent"]
    initial = old["proof"]["independent"]["initial"]
    stats = {k: prior_scores[k] for k in ("raw", *OLD)}
    diag = {k: dict.fromkeys(LOCAL, 0) for k in ALL}
    result = {
        "stats": stats,
        "diag": diag,
        "proof": {},
        "other": 0,
        "different": 0,
        "proposed": len(src["trace"]),
    }
    if d["status"] != "ok":
        if src["rules"] or src["trace"] or not prior_scores["raw"]["valid"] == 0:
            raise ValueError("Invalid rejection")
        for m in POLICIES:
            if (
                src["solutions"][m] != {"status": "generation_rejected"}
                or not stats["equal"]["generation_rejected"]
            ):
                raise ValueError("Rejection credited")
            stats[m] = stats["equal"]
        return result
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    replay(p, obj, base["rules"]["program"], src)
    result["different"] = sum(
        a != b
        for a, b in zip(src["rules"]["median"], src["rules"]["window"], strict=True)
    )
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    truth = initial["ops"]
    raw = stats["raw"]
    other = int(raw["complete"] and family(truth) == "other")
    result["other"] = other
    attainable = int(other and old["diag"]["independent"]["reference"])
    if other and (
        len(truth) != len(p.stitches) or solve(p, truth)[0]["feasible"] != attainable
    ):
        raise ValueError("Changed feasibility")
    tr = as_trace(initial)
    cache = {
        compact(entry["solutions"][m]): (stats[m], old["proof"]["independent"][m])
        for m in OLD
    }
    ctx = None
    for m in POLICIES:
        ev = src["solutions"][m]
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
        stats[m], result["proof"][m] = cache[key]
    for m in ALL:
        check(stats[m], raw, exact)
        codes = (base if m in OLD else src)["rules"][m]
        ops = expand(obj, codes)
        v = local(p, truth, ops)
        diag[m].update(
            v, reference=attainable, other_verified=int(other and stats[m]["verified"])
        )
        if attainable:
            a, w = relax(p, truth, ops)
            diag[m].update(a)
            result["proof"]["relax_" + m] = w
        if m in OLD:
            baseline = old["diag"]["independent"]["by"][m]
            if (
                any(baseline[k] != v[k] for k in v)
                or baseline["feasible"] != diag[m]["joint"]
            ):
                raise ValueError("Local replay mismatch")
    if len({diag[m]["eligible"] for m in ALL[1:]}) != 1:
        raise ValueError("Changed eligible donors")
    same_roles(
        [base["rules"][m] for m in OLD[1:]] + [src["rules"][m] for m in POLICIES]
    )
    return result


def summarize(rows):
    table, tests = [], []
    for tag, g in groups(rows):
        raw = aggregate([r["stats"]["raw"] for r in g], RAW)
        for m in ALL:
            counts = {k: sum(r["diag"][m][k] for r in g) for k in LOCAL}
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "policy": m,
                    **{"raw_" + k: v for k, v in raw.items()},
                    **aggregate([r["stats"][m] for r in g], FIELDS),
                    "other_complete": sum(r["other"] for r in g),
                    **counts,
                    "proposed": sum(r["proposed"] for r in g),
                    "different": sum(r["different"] for r in g),
                    "changed_designs": sum(r["different"] > 0 for r in g),
                }
            )
        for a, b in TESTS:
            fields = METRICS + EXTRA
            delta = np.array(
                [[r["stats"][a][k] - r["stats"][b][k] for k in fields] for r in g],
                float,
            )
            for j, k in enumerate(fields):
                if k.endswith("_ppm"):
                    delta[:, j] /= 1e6
            for k, z, ci in zip(fields, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, k, z, ci))
    return {"summary.csv": table, "contrasts.csv": tests}


def grade_one(task):
    ref, base, old, src, out, stamp, h = task
    i = src["rank"]
    f = out / f"case_{i:03d}.json"
    if not f.exists():
        r = case(ref, base, old, src)
        record_json(
            f,
            json.loads(
                compact(
                    {
                        "rank": i,
                        "source": stamp,
                        "input": h,
                        "unseen": old["unseen"],
                        **r,
                    }
                )
            ),
        )
    row = read(f)
    if (
        row["rank"] != i
        or row["source"] != stamp
        or row["input"] != h
        or row["unseen"] != old["unseen"]
    ):
        raise ValueError("Wrong score")
    del row["proof"]
    return row, f.name, digest(f)


def run(paired, refs, base, baseline, pred, out, first, workers):
    part = "first" if first else "all"
    b, bf = prior(base)
    old, gf = inputs(baseline, "all", "grade_receiver")
    meta = read(pred / "protocol.json")
    files = sealed(pred, part)
    n = 8 if first else 500
    checks = {
        f: digest(Path("sewable/eval") / f) for f in ("metrics.py", "sewability.py")
    }
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["code"] != digest(Path(__file__).with_name("predict_inverse_gather.py"))
        or meta["helpers"] != helpers()
        or (meta["small"] and not first)
        or len(files) != n
        or b["paired"] != meta["paired"]
        or meta["paired"] != digest(paired / "paired.json")
        or meta["base"] != digest(base / "all/done.json")
        or old["refs"] != digest(refs)
        or old["checks"] != checks
        or old["input"] != digest(base / "protocol.json")
        or read(baseline / "input_all.json")
        != {"source": digest(baseline / "protocol.json"), "input": meta["base"]}
    ):
        raise ValueError("Changed archive")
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
                        "grade_receiver",
                        "train_inverse_gather",
                        "score_joint_runs",
                        "solve_shared_lengths",
                        "summarize_visual_mates",
                    )
                ),
            },
            "pred": digest(pred / "protocol.json"),
            "baseline": digest(baseline / "all/done.json"),
            "checks": checks,
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        src = checked(pred, files, i)
        prior_row = checked(baseline, gf, i)
        if src["base"] != bf[name] or prior_row["input"] != bf[name]:
            raise ValueError("Wrong case")
        tasks.append(
            (ref, checked(base, bf, i), prior_row, src, out, stamp, files[name])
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
        raise ValueError("Lost cases")
    finish(out, part, seals, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "baseline", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    run(**vars(ap.parse_args()))
