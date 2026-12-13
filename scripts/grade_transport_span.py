"""Independently rematch the transported drawing and audit frozen ordinary edges."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_gather_span import SCOPES, affected, flags, region, states
from compare_vertex_transfer import inputs
from direct_gather_mode import family, finish
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_gather_span import anchored
from grade_port_stream import FIELDS, METRICS, RAW, evaluate
from predict_gather_span import RULES
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_anonymous import inventory
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

ARMS = ("transfer",)
ALL = ("base", "transfer")


def fixed(b, old, src):
    prev = b["independent"]
    a, c = states(prev)
    if a is None:
        return []
    u, v = states(src)
    if u is None:
        raise ValueError("Lost drawing")
    ops = old["proof"]["independent"]["initial"]["ops"]
    spec = affected(prev["drawing"]["geometry"], b["rules"]["independent"])
    ids = np.array([SCOPES.index(region(t, *spec)) for t in ops], dtype=int)
    rows = []
    for stage, left, right in (("raw", a, u), ("solved", c, v)):
        x, y = flags(left, ops), flags(right, ops)
        if x is None or y is None:
            raise ValueError("Missing projection")
        if stage == "raw" and (x[ids >= 3] != y[ids >= 3]).any():
            raise ValueError("Changed protected seam pass")
        for i, scope in enumerate(SCOPES):
            sel = ids == i
            if not sel.any():
                continue
            rows.append(
                {
                    "scope": scope,
                    "rule": stage,
                    "seams": int(sel.sum()),
                    "prior": int(x[sel].sum()),
                    "over": int(y[sel].sum()),
                    "fixed": int((x & ~y & sel).sum()),
                    "harmed": int((~x & y & sel).sum()),
                }
            )
    return rows


def assess_case(ref, target, b, old, src):
    truth = reference(ref)
    prev = b["independent"]
    d = src["drawing"]
    sols = src["solutions"]
    by = {"base": old["checks"]["independent"]}
    proof = {"base": old["proof"]["independent"]}
    if src["info"]["eighths"] == 0:
        if prev["drawing"] != d or any(sols[k] != prev["solutions"][k] for k in RULES):
            raise ValueError("Stale reuse")
        by["transfer"] = by["base"]
        proof["transfer"] = proof["base"]
    else:
        if d["status"] != "ok" or prev["drawing"]["status"] != "ok":
            raise ValueError("Changed rejection")
        exact = int(contour_key(*structure(d["geometry"])) == target)
        entry = {
            "drawing": d,
            "solutions": {
                "equal": sols["equal"],
                "measured": sols["equal"],
                "program": sols["independent"],
            },
        }
        scores, traces = evaluate(ref, target, truth, entry, exact)
        by["transfer"] = {
            "raw": scores["raw"],
            "equal": scores["equal"],
            "independent": scores["program"],
        }
        proof["transfer"] = {
            "initial": traces["initial"],
            "equal": traces["equal"],
            "independent": traces["program"],
        }
    other = {
        m: int(
            bool(by[m]["raw"]["complete"])
            and family(proof[m]["initial"]["ops"]) == "other"
        )
        for m in ALL
    }
    items = anchored(
        truth,
        {"base": prev["drawing"], "transfer": d},
        proof["base"]["initial"],
        b["rules"],
    )
    return {
        "checks": by,
        "proof": proof,
        "other": other,
        "items": items,
        "fixed": fixed(b, old, src),
        "info": src["info"],
    }


def transitions(rows):
    table = []
    for stage in ("raw", "solved"):
        for scope in ("all", *SCOPES):
            group = [
                v
                for r in rows
                for v in r["fixed"]
                if v["rule"] == stage and (scope == "all" or v["scope"] == scope)
            ]
            counts = {
                k: sum(v[k] for v in group)
                for k in ("seams", "prior", "over", "fixed", "harmed")
            }
            if counts["prior"] - counts["fixed"] + counts["harmed"] != counts["over"]:
                raise ValueError("Inconsistent transitions")
            if len(rows) == 500 and counts["seams"] != {
                "all": 8947,
                "other": 711,
                "modal": 117,
            }.get(scope, counts["seams"]):
                raise ValueError("Missing seams")
            table.append({"n": len(rows), "rule": stage, "scope": scope, **counts})
    return table


def movement(rows):
    info = [r["info"] for r in rows]
    mm = [a["max_um"] for a in info if a["eighths"]]
    free, closed, locked = np.sum([a["edges"] for a in info], axis=0)
    return [
        {
            "n": len(rows),
            "open_edges": int(free),
            "closed_edges": int(closed),
            "locked_edges": int(locked),
            "changed": len(mm),
            "backtracked": sum(0 < a["eighths"] < 8 for a in info),
            "reverted": sum(a["panels"] > 0 and not a["eighths"] for a in info),
            "median_um": round(float(np.median(mm))) if mm else 0,
            "max_um": max(mm, default=0),
        }
    ]


def dimensions(rows):
    table = []
    for modal, expected in [(False, 711), (True, 117)]:
        seq = [
            (r["rank"], t["errors"])
            for r in rows
            for t in r["items"]
            if t["modal"] == modal
        ]
        if len(rows) == 500 and len(seq) != expected:
            raise ValueError("Unexpected cohort")
        if not seq:
            continue
        for m in ARMS:
            common = [(i, np.array([e["base"], e[m]])) for i, e in seq if m in e]
            if not common:
                raise ValueError("No paired support")
            ids = np.unique([i for i, _ in common], return_inverse=True)[1]
            n = int(ids.max() + 1)
            weights = np.random.default_rng(1212).multinomial(n, np.ones(n) / n, 10000)
            den = weights @ np.bincount(ids)
            for j, k in enumerate(("donor", "receiver")):
                a, b = np.array([v[:, j] for _, v in common]).T
                diff = np.abs(b) - np.abs(a)
                means = (weights @ np.bincount(ids, weights=diff)) / den
                lo, hi = np.percentile(means, [2.5, 97.5])
                table.append(
                    {
                        "n": len(rows),
                        "subset": "modal" if modal else "other",
                        "method": m,
                        "metric": k,
                        "designs": n,
                        "paired": len(common),
                        "missing": len(seq) - len(common),
                        "base_bias_um": round(1000 * a.mean()),
                        "bias_um": round(1000 * b.mean()),
                        "base_mae_um": round(1000 * abs(a).mean()),
                        "mae_um": round(1000 * abs(b).mean()),
                        "delta_um": round(1000 * diff.mean()),
                        "lo": round(1000 * lo),
                        "hi": round(1000 * hi),
                    }
                )
    return table


def summarize(rows):
    summary = []
    tests = []
    pairs = [(m, k, "base", k) for m in ARMS for k in RULES] + [
        (m, "independent", m, "equal") for m in ALL
    ]
    for tag, g in groups(rows):
        for m in ALL:
            raw = aggregate([r["checks"][m]["raw"] for r in g], RAW)
            for k in RULES:
                summary.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": m,
                        "rule": k,
                        **{"raw_" + a: b for a, b in raw.items()},
                        **aggregate([r["checks"][m][k] for r in g], FIELDS),
                        "other_complete": sum(r["other"][m] for r in g),
                        "other_verified": sum(
                            r["other"][m] * r["checks"][m][k]["verified"] for r in g
                        ),
                    }
                )
        for m, k, a, b in pairs:
            diff = np.array(
                [
                    [
                        (r["checks"][m][k][j] - r["checks"][a][b][j])
                        / (1e6 if j.endswith("_ppm") else 1)
                        for j in METRICS
                    ]
                    for r in g
                ]
            )
            for j, v, ci in zip(METRICS, diff.T, interval(diff), strict=True):
                tests.append({**effect(tag, m, a, j, v, ci), "rule": k, "baseline": b})
    result = {"summary.csv": summary, "pairs.csv": tests}
    d = dimensions(rows)
    if d:
        result["dimensions.csv"] = d
    result["transfer.csv"] = transitions(rows)
    result["motion.csv"] = movement(rows)
    return result


def one(task):
    path, meta, ref, target, b, old, src = task
    if not path.exists():
        record_json(
            path, json.loads(compact({**meta, **assess_case(ref, target, b, old, src)}))
        )
    r = read(path)
    if any(r[k] != v for k, v in meta.items()):
        raise ValueError("Changed cache")
    del r["proof"]
    return path.name, digest(path), r


def run(paired, refs, base, grade, pred, out, first, workers):
    part = "first" if first else "all"
    n = 8 if first else 500
    _, bf = prior(base)
    old, gf = inputs(grade, "all", "grade_receiver")
    cfg, pf = inputs(pred, part, "transport_gather_span")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(pf) != n
        or old["refs"] != digest(refs)
        or cfg["base"] != digest(base / "all/done.json")
        or read(base / "protocol.json")["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Wrong inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_port_stream",
                    "predict_gather_span",
                    "grade_gather_span",
                    "transport_gather_span",
                    "audit_gather_span",
                    "score_stitch_vertex",
                    "direct_gather_mode",
                    "run_free_boundary",
                    "grade_direct_control",
                    "compare_donor_fidelity",
                    "score_stitch_program",
                    "grade_receiver",
                    "compare_vertex_transfer",
                    "score_anonymous",
                    "guard_cut_geometry",
                    "summarize_visual_mates",
                    "score_coupled_images",
                )
            ),
            "refs": old["refs"],
            "input": digest(pred / "protocol.json"),
            "baseline": digest(grade / "all/done.json"),
            "checks": {
                f: digest(Path("sewable/eval") / f)
                for f in ("metrics.py", "sewability.py")
            },
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    train, library = inventory(paired, False)
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        b, v, src = [
            checked(root, files, i)
            for root, files in ((base, bf), (grade, gf), (pred, pf))
        ]
        key = contour_key(*structure(json.loads(ref["geometry_text"])))
        unseen = int(key not in library)
        if (
            ref["design_id"] in train
            or v["unseen"] != unseen
            or not v["input"] == src["base"] == bf[f.name]
            or src["source"] != digest(pred / "protocol.json")
        ):
            raise ValueError("Contamination or stale grade")
        tasks.append(
            (
                f,
                {"rank": i, "source": stamp, "input": pf[f.name], "unseen": unseen},
                ref,
                key,
                b,
                v,
                src,
            )
        )
    rows = []
    seals = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (key, h, row) in enumerate(pool.map(one, tasks), 1):
            rows.append(row)
            seals[key] = h
            if i % 25 == 0:
                print(i, flush=True)
    if len(rows) != n:
        raise ValueError("Missing design")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    finish(out, part, seals, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "grade", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)

    run(**vars(ap.parse_args()))
