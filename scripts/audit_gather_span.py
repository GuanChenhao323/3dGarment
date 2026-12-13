"""Attribute reach of the span supervision on frozen baseline stitch addresses."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_gather_span import ARMS
from predict_inverse_gather import prior
from predict_stitch_program import digest, record_json
from predict_stitch_vertex import ERRORS
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

SCOPES = ("other", "modal", "wrong_role", "neighbor", "remote", "absent")
STAGES = ("raw", "solved", "splice")


def endpoints(k, sizes):
    name, i = k
    if not 0 <= i < sizes[name]:
        raise ValueError("Bad edge")
    return {(name, i), (name, (i + 1) % sizes[name])}


def affected(obj, rules):
    sizes = {v["name"]: len(v["verts"]) for v in obj["panels"]}
    predicted = {pair(*v[1:3]): v for v in expand(obj, rules) if v[0] == "gather"}
    touched = {t for a, b in predicted for k in (a, b) for t in endpoints(k, sizes)}
    return sizes, predicted, touched


def region(t, sizes, predicted, touched):
    if not predicted:
        return "absent"
    key = pair(*t[1:3])
    if key in predicted:
        if t[0] != "gather" or tuple(t[1]) != tuple(predicted[key][1]):
            return "wrong_role"
        return "modal" if round(t[3], 5) == 1.1 else "other"
    if any(endpoints(k, sizes) & touched for k in key):
        return "neighbor"
    return "remote"


def splice(base, new, touched):
    obj = deepcopy(base)
    if base["stitches"] != new["stitches"]:
        raise ValueError("Different pairs")
    for p, q in zip(obj["panels"], new["panels"], strict=True):
        if {k: v for k, v in p.items() if k != "verts"} != {
            k: v for k, v in q.items() if k != "verts"
        } or len(p["verts"]) != len(q["verts"]):
            raise ValueError("Not a vertex intervention")
        for i, v in enumerate(q["verts"]):
            if (p["name"], i) in touched:
                p["verts"][i] = v
    return obj


def states(entry):
    d = entry["drawing"]
    if d["status"] != "ok":
        return None, None
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    ev = entry["solutions"]["independent"]
    return p, (restore(p, **ev["step"]) if ev["status"] == "ok" else None)


def flags(p, ops):
    if p is None:
        return None
    return np.array([residual(p, t) > 3 for t in ops], dtype=bool)


def case(base, old, new):
    v = base["independent"]
    p, q = states(v)
    stats = old["checks"]["independent"]
    if p is None:
        if stats["raw"]["matched"]:
            raise ValueError("Matched rejection")
        return []
    obj = v["drawing"]["geometry"]
    spec = affected(obj, base["rules"]["independent"])
    ops = old["proof"]["independent"]["initial"]["ops"]
    region_ids = np.array([SCOPES.index(region(t, *spec)) for t in ops], dtype=int)
    before, after = flags(p, ops), flags(q, ops)
    if (
        len(ops) != stats["raw"]["matched"]
        or before.sum() != stats["raw"]["over"]
        or (after is not None and after.sum() != stats["independent"]["over"])
    ):
        raise ValueError("Baseline mismatch")
    rows = []
    for arm in ARMS:
        u, w = states(new[arm])
        local = None
        if u is not None:
            mixed = splice(obj, new[arm]["drawing"]["geometry"], spec[2])
            try:
                local = parse_output(compact(mixed), "geometry")[0]
            except ERRORS:
                pass
        full = flags(u, ops)
        subset = flags(local, ops)
        if subset is not None:
            far = region_ids >= SCOPES.index("remote")
            near = region_ids < SCOPES.index("neighbor")
            if (subset[far] != before[far]).any() or (subset[near] != full[near]).any():
                raise ValueError("Locality failed")
        for stage, a, b in zip(
            STAGES, (before, after, before), (full, flags(w, ops), subset), strict=True
        ):
            for i, scope in enumerate(SCOPES):
                sel = region_ids == i
                if not sel.any():
                    continue
                record = {
                    "method": arm,
                    "rule": stage,
                    "scope": scope,
                    "seams": int(sel.sum()),
                    "missing": 0,
                    "prior": 0,
                    "over": 0,
                    "fixed": 0,
                    "harmed": 0,
                }
                if a is None or b is None:
                    record["missing"] = int(sel.sum())
                else:
                    record.update(
                        prior=int(a[sel].sum()),
                        over=int(b[sel].sum()),
                        fixed=int((a & ~b & sel).sum()),
                        harmed=int((~a & b & sel).sum()),
                    )
                rows.append(record)
    return rows


def summarize(rows):
    result = []
    for arm in ARMS:
        for stage in STAGES:
            items = [
                v
                for r in rows
                for v in r["items"]
                if v["method"] == arm and v["rule"] == stage
            ]
            for scope in ("all", *SCOPES):
                group = [v for v in items if scope == "all" or v["scope"] == scope]
                totals = {
                    k: sum(v[k] for v in group)
                    for k in ("seams", "missing", "prior", "over", "fixed", "harmed")
                }
                if (
                    totals["prior"] - totals["fixed"] + totals["harmed"]
                    != totals["over"]
                ):
                    raise ValueError("Accounting error")
                if len(rows) == 500 and totals["seams"] != {
                    "all": 8947,
                    "other": 711,
                    "modal": 117,
                }.get(scope, totals["seams"]):
                    raise ValueError("Changed population")
                result.append(
                    {
                        "n": len(rows),
                        "method": arm,
                        "rule": stage,
                        "scope": scope,
                        "designs": sum(v["missing"] == 0 for v in group)
                        if scope != "all"
                        else sum(
                            any(
                                v["method"] == arm
                                and v["rule"] == stage
                                and not v["missing"]
                                for v in r["items"]
                            )
                            for r in rows
                        ),
                        **totals,
                    }
                )
    return {"summary.csv": result}


def run(base, grade, pred, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    _, bf = prior(base)
    _, gf = inputs(grade, "all", "grade_receiver")
    meta, pf = inputs(pred, part, "predict_gather_span")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(pf) != n
        or meta["small"]
        or meta["base"] != digest(base / "all/done.json")
    ):
        raise ValueError("Invalid inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "predict_gather_span",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                    "free_boundary_lengths",
                    "repair_rectangular_panels",
                    "score_stitch_program",
                    "direct_gather_mode",
                )
            ),
            "baseline": digest(grade / "all/done.json"),
            "input": digest(pred / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    rows = []
    files = {}
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        b, g, v = [
            checked(root, seal, i)
            for root, seal in ((base, bf), (grade, gf), (pred, pf))
        ]
        if not g["input"] == bf[f.name] == v["base"]:
            raise ValueError("Unpaired drawing")
        row = {"rank": i, "source": stamp, "input": pf[f.name], "items": case(b, g, v)}
        record_json(f, row)
        rows.append(row)
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "grade", "pred", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
