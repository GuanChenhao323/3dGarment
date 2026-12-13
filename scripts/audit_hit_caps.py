"""Separate residual caps on satisfied and failed predictions at fixed target seams."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from count_seam_hits import optimize
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_inverse_gather import prior
from predict_seam_hits import policy
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from shared_lengths import TARGET
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

ARMS = ("independent", "within")
MODES = ("none", "hit", "miss", "both")


def limits(ops, errors, retain, mode):
    rules = list(retain)
    caps = [TARGET] * len(rules)
    if mode not in MODES:
        raise ValueError("Unknown protection")
    for t, e in zip(ops, errors, strict=True):
        if e <= 3:
            rules.append(t)
            caps.append(min(e, TARGET) if mode in ("hit", "both") else TARGET)
        elif mode in ("miss", "both"):
            rules.append(t)
            caps.append(e)
    return rules, caps


def feasible(p, rules, caps):
    try:
        return optimize(p, rules, caps)
    except RuntimeError as exc:
        if "HiGHS Status 8:" not in str(exc):
            raise
        return None


def audit(p, truth, ops, q, cert):
    errors = [residual(q, t) for t in ops]
    lookup = {pair(*op[1:3]): op for op in ops}
    initial = failures(p)
    keep = [t for t in truth if residual(q, t) <= 3]
    out = []
    for item in cert:
        if item["solution"] is None:
            continue
        t = truth[item["slot"]]
        retain = [*keep, t, lookup[pair(*t[1:3])]]
        entry = {"slot": item["slot"], "prior_clean": item["clean"]}
        for mode in MODES:
            rules, caps = limits(ops, errors, retain, mode)
            sol = feasible(p, rules, caps)
            clean = False
            if sol is not None:
                v = restore(p, sol)
                if any(
                    residual(v, s)
                    > max(TARGET if s[0] == "seam_equal" else 0, c) + 1e-5
                    for s, c in zip(rules, caps, strict=True)
                ):
                    raise ValueError("Invalid cap")
                clean = not (
                    failures(v) - initial
                    or _degenerate_edges(v, SolverConfig().min_edge_mm, p)
                )
            entry[mode] = {"solution": sol, "clean": int(clean)}
        flags = {k: entry[k]["solution"] is not None for k in MODES}
        if not flags["none"] or flags["both"] > min(flags["hit"], flags["miss"]):
            raise ValueError("Non-nested feasibility")
        out.append(entry)
    return out


def summarize(rows):
    tables = []
    for m in ARMS:
        for selection in ("all", "prior_clean"):
            pool = [
                v for x in rows for v in x[m] if selection == "all" or v["prior_clean"]
            ]
            for mode in MODES:
                tables.append(
                    {
                        "method": m,
                        "n": len(rows),
                        "subset": selection,
                        "scope": mode,
                        "targets": len(pool),
                        "feasible": sum(v[mode]["solution"] is not None for v in pool),
                        "clean": sum(v[mode]["clean"] for v in pool),
                    }
                )
    return tables


def run(base, baseline, pred, grade, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    _, pf = inputs(pred, part, "predict_gather_contrast")
    _, cf = inputs(grade, part, "grade_seam_hits")
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_seam_hits",
                    "predict_seam_hits",
                    "count_seam_hits",
                    "shared_lengths",
                    "free_boundary_lengths",
                )
            ),
            "grade": digest(grade / "protocol.json"),
            "baseline": digest(baseline / "all/done.json"),
            "pred": digest(pred / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "grade": digest(grade / part / "done.json"),
            "pred": digest(pred / part / "done.json"),
        },
    )
    rows = []
    files = {}
    for i in range(1, 9 if first else 501):
        path = out / f"case_{i:03d}.json"
        score = checked(grade, cf, i)
        row = {"source": stamp, "rank": i, "input": cf[path.name]}
        for m in ARMS:
            cert = score["arms"][m]["certificates"]
            row[m] = []
            if not cert:
                continue
            src = checked(pred, pf, i)
            old = checked(baseline, gf, i)
            d = checked(base, bf, i)
            if not old["input"] == src["base"] == bf[path.name]:
                raise ValueError("Changed drawing")
            obj = d["independent"]["drawing"]["geometry"]
            p = parse_output(compact(obj), "geometry")[0]
            codes, ev = policy(d, src, m)
            truth = old["proof"]["independent"]["initial"]["ops"]
            row[m] = audit(p, truth, expand(obj, codes), restore(p, **ev["step"]), cert)
        record_json(path, row)
        files[path.name] = digest(path)
        rows.append(row)
    finish(out, part, files, {"summary.csv": summarize(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "baseline", "pred", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
