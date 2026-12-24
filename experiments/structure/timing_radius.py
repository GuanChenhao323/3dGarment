"""Enlarge only the late solver's radius to cover the final early drawing."""

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import free_boundary_lengths as solver
from compare_visible_repairs import pair
from guard_cut_geometry import failures
from score_stitch_program import parse_output, reference
from solve_local_seam_graph import residual

from experiments.structure import audit_novel_counts as old
from experiments.structure import closure_motion as motion
from experiments.structure import closure_timing as src
from experiments.structure import draw_novel_counts as model
from sewable.gen.stitch_program import compact

SPEC = Path("docs/timing-radius.md")
STUDY = "timing_radius"
ARCHIVES = {
    motion.STUDY: "fe79fc610c964f59012aaad67f4fce4a53abca15ec29cf60fa2fb2a14383d36d",
    src.STUDY: motion.ARCHIVES[src.STUDY],
    "boundary_swaps": motion.ARCHIVES["boundary_swaps"],
}
EPS = 1e-5
REASONS = ("infeasible", "over_radius", "cut", "clean", "unresolved")
ARMS = ("late", "wide", "full")


def project(p, ops, radius):
    if radius < 10:
        raise ValueError("Shrinking the envelope")
    # Single-process replay. Keep the archived decoder and all guards intact.
    with patch.object(solver, "optimize", partial(solver.optimize, budget=radius)):
        return src.project({"declared": ops}, p)["declared"]


def diagnose(p, ops, radius):
    try:
        sol = solver.optimize(p, ops, turn=True, hard=True)
        if sol is None:
            return {"cause": "infeasible"}
        q = solver.restore(p, sol)
        peak = motion.peak(q, p)
        err = max(residual(q, op) for op in ops)
        if peak > sol["radius"] + EPS or err > 3 + EPS:
            raise ValueError("Inconsistent hard replay")
        cut = int(bool(failures(q)))
        cause = (
            "over_radius" if sol["radius"] > radius + EPS else "cut" if cut else "clean"
        )
        return {"cause": cause, "solution": sol, "peak": peak, "worst": err, "cut": cut}
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        return {"cause": "unresolved", "error": str(exc)}


def saved(row, shift, k):
    v = shift["results"][k]
    result = src.entry(row, k)["solved"]
    if not v["valid"] or v["ready"] != result["ready"]:
        raise ValueError("Invalid archived result")
    return {**result, **{f: v[f] for f in ("iou", "chamfer", "total")}, "valid": 1}


def evaluate(items, sig, ref):
    shift, row, swap = items
    if shift["input"][:2] != sig[1:] or shift["eligible"] != row["eligible"]:
        raise ValueError("Parent drift")
    if not row["eligible"]:
        return {"eligible": 0}
    late = src.entry(row, "late")
    p = parse_output(compact(late["drawing"]["geometry"]), "geometry")[0]
    ops = sorted(row["ops"], key=lambda t: pair(*t[1:3]))
    replay = project(p, ops, 10.0)
    if replay != late["solution"]:
        raise ValueError("10 mm projection changed")
    q = model.match.restore(p, **replay["step"])
    src.replay(late["solved"], src.report(q, row["ops"]))
    scores = {k: saved(row, shift, k) for k in ("full", "late")}
    radius = max(10.0, scores["full"]["total"])
    if radius == 10.0:
        sol = replay
        scores["wide"] = scores["late"]
    else:
        sol = project(p, ops, radius)
        if sol["status"] == "solver_failed":
            scores["wide"] = {"valid": 0, "length": 0, "ready": 0}
        elif sol["status"] == "ok":
            q = model.match.restore(p, **sol["step"])
            panels = {a[0]: b[0] for a, b in swap["results"]["image"]["witness"]}
            target = {
                g.name: g
                for g in motion.metrics._geoms(reference(ref)[0], 2.0, "centroid")
            }
            scores["wide"] = {
                **src.report(q, row["ops"]),
                **motion.fidelity(q, target, panels),
                "valid": 1,
                "total": motion.peak(q, p),
            }
        else:
            raise ValueError("Unexpected status")
    if any(z["total"] > radius + EPS for z in scores.values() if z["valid"]):
        raise ValueError("Envelope breach")
    gain = int(scores["full"]["ready"] > scores["late"]["ready"])
    proof = diagnose(p, ops, radius) if gain and not scores["wide"]["ready"] else {}
    return {
        "eligible": 1,
        "miss": row["miss"],
        "gain": gain,
        "radius": radius,
        "scores": scores,
        "solution": sol,
        "proof": proof,
    }


def summarize(sub, head):
    out = []
    pairs = []
    for k in ARMS:
        valid = [r["scores"][k] for r in sub if r["scores"][k]["valid"]]
        fields = {
            f: sum(z[f] for z in valid) for f in ("length", "ready", "cut", "over")
        }
        avg = {
            f + "_micro": round(1e6 * sum(z[f] for z in valid) / len(valid))
            if valid
            else "na"
            for f in ("total", "iou", "chamfer")
        }
        out.append({**head, "arm": k, "failed": len(sub) - len(valid), **fields, **avg})
    for b in ("late", "full"):
        r = {**head, "a": "wide", "b": b}
        data = [(z["scores"]["wide"], z["scores"][b]) for z in sub]
        for f in ("length", "ready"):
            d = [x[f] - y[f] for x, y in data]
            r[f + "_gain"] = d.count(1)
            r[f + "_loss"] = d.count(-1)
        changes = [
            u - v
            for x, y in data
            if x["valid"]
            for u, v in zip(x["flags"], y["flags"], strict=True)
        ]
        pairs.append(
            {
                **r,
                "paired_seams": len(changes),
                "fixed": changes.count(-1),
                "broken": changes.count(1),
            }
        )
    return out, pairs


def tables(rows):
    totals = []
    pairs = []
    for group, n in (("eligible", 177), ("miss", 59), ("gain", 57)):
        sub = [r for r in rows if r.get(group)]
        if len(sub) != n:
            raise ValueError("Group drift")
        a, b = summarize(sub, {"group": group, "n": n})
        totals.extend(a)
        pairs.extend(b)
    sub = [r for r in rows if r.get("gain")]
    causes = [r["proof"].get("cause", "recovered") for r in sub]
    if any(
        (c == "recovered") != bool(r["scores"]["wide"]["ready"])
        for c, r in zip(causes, sub, strict=True)
    ):
        raise ValueError("Missing diagnostic")
    counts = {k: causes.count(k) for k in (*REASONS, "recovered")}
    if sum(counts.values()) != 57:
        raise ValueError("Unknown cause")
    return {
        "timing_radius.csv": totals,
        "timing_radius_pairs.csv": pairs,
        "timing_radius_causes.csv": [counts],
    }


def run(root, paired, refs, published):
    old.private(root)
    cohort = old.cohort(paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "solver": old.digest(Path(solver.__file__)),
        "motion": old.digest(Path(motion.__file__)),
        "metrics": old.digest(Path(motion.metrics.__file__)),
        "source": old.digest(Path(src.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(path, f, i) for path, f in arc]
            z = evaluate(items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
