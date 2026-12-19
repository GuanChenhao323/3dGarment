"""Separate ease-ratio failures from length feasibility on selected native drawings."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from close_program_balance import transform
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from repeat_typed_grade import ALL
from run_free_boundary import grade, mapping_of
from score_coupled_images import cohort
from score_stitch_program import checked as inspect
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_chord_cones import coordinates, scaffold, solve
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def tighten(p, ops):
    ids, edges = scaffold(p)

    def limit(op):
        return 0.99 if op[0] == "ease" else 3.0

    if all(residual(p, x) <= limit(x) for x in ops):
        return p, "raw", 0.0, []
    weighted = edges.copy()
    seen = set()
    for op in ops:
        for ref in map(tuple, op[1:3]):
            if ref in seen:
                raise ValueError("Shared seam operand")
            seen.add(ref)
            if op[0] == "ease":
                a, b, v, k, u = edges[ref]
                weighted[ref] = (a, b, v, k * 2.99 / 0.99, u)
    delta, status, path = coordinates(weighted, ops, len(ids), 10)
    if delta is None:
        return None, status, None, path
    peak = float(np.abs(delta).sum(axis=1).max())
    q = p.copy()
    for k, panel in q.panels.items():
        transform(
            panel,
            panel.vertices
            + np.array([delta[ids[k, i]] for i in range(len(panel.vertices))]),
        )
    for ref, (s, t, v, k, _) in edges.items():
        expected = k * np.linalg.norm(v + delta[t] - delta[s])
        if abs(q.edge(ref).length() - expected) > 1e-5:
            raise ValueError("Geometry replay mismatch")
    if peak > 10.00001 or any(residual(q, x) > limit(x) + 1e-5 for x in ops):
        raise ValueError("Unmet projection target")
    return q, status, peak, path


def evaluate(p, ops, trace, ctx, strict):
    q, status, peak, path = tighten(p, ops) if strict else solve(p, ops, 10)
    z = dict.fromkeys(
        (
            "built",
            "clean",
            "directed",
            "t2",
            "ease_fail",
            "other_fail",
            "verified",
            "joint",
        ),
        0,
    )
    meta = {"status": status, "peak": peak, "path": path}
    if q is not None:
        z["built"] = 1
        z["clean"] = int(not failures(q))
        z["directed"] = int(all(residual(q, op) <= 3 for op in trace["oracle"]))
        report, _, _ = inspect(q, ctx[-1])
        bad = Counter(x["check"] for x in report["items"] if x["status"] == "fail")
        z["ease_fail"] = bad["ease_ratio"]
        z["other_fail"] = sum(bad.values()) - z["ease_fail"]
        stats = {
            "complete": 1,
            "matched": len(ops),
            "t1_fail": 1 - z["clean"],
            "cut_directed": z["clean"] * z["directed"],
        }
        parts, details = grade(q, ctx, trace, stats)
        z.update(t2=parts["t2"], verified=parts["verified"])
        meta.update(proof=details, score=parts, failures=dict(bad))
    return z, meta


def one(d, r, b, truth):
    results = {}
    cache = {}
    detail = []
    for s, limit in b["runs"].items():
        if limit is None:
            continue
        v = d["runs"][s]
        j = d["entries"][v["pair"]]["draft"]
        obj = d["drawings"][j]["geometry"]
        record = r["proofs"][j]
        tr = as_trace(record["initial"])
        p = parse_output(compact(obj), "geometry")[0]
        ctx = mapping_of(p, truth, tr)
        scores = {}
        for m in ("original", "pair", "mode", "declared"):
            ops = (
                record["privileged"]["ops"]
                if m == "declared"
                else expand(obj, d["entries"][v[m]]["rules"])
            )
            for method in ("uniform", "tight"):
                key = j, compact(ops), method
                if key not in cache:
                    z, meta = evaluate(p, ops, tr, ctx, method == "tight")
                    cache[key] = z, len(detail)
                    detail.append(meta)
                z, idx = cache[key]
                full = r["scores"][s][m]["full_rule"]
                scores[m + "_" + method] = {
                    **z,
                    "full": full,
                    "joint": z["verified"] * full,
                    "index": idx,
                }
                if m == "declared" and method == "uniform":
                    old = limit.get("rotation", {})
                    if (
                        z["verified"] != old.get("verified", 0)
                        or z["built"] != int("cut" in old)
                        or z["t2"] != old.get("t2", 0)
                    ):
                        raise ValueError("Changed control")
        results[s] = scores
    return {"scores": results, "detail": detail}


def tables(rows):
    totals = []
    for seed in (*ALL, "pooled"):
        for m in ("original", "pair", "mode", "declared"):
            for method in ("uniform", "tight"):
                pairs = [
                    (r["rank"], v[m + "_" + method], v[m + "_uniform"])
                    for r in rows
                    for s, v in r["scores"].items()
                    if seed == "pooled" or s == seed
                ]
                if not pairs:
                    continue

                def affected(a, b, pairs=pairs):
                    return len(
                        {i for i, x, y in pairs if x["joint"] == a and y["joint"] == b}
                    )

                z = {
                    k: sum(x[k] for _, x, _ in pairs)
                    for k in pairs[0][1]
                    if k != "index"
                }
                totals.append(
                    {
                        "seed": seed,
                        "method": m,
                        "projection": method,
                        "n": len(pairs),
                        **z,
                        "unique_joint": len({i for i, x, _ in pairs if x["joint"]}),
                        "gained_designs": affected(1, 0),
                        "lost_designs": affected(0, 1),
                    }
                )
    return {"nativeease_selected.csv": totals}


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "forest_patterns": "draw_forest_programs",
        "forest_verification": "grade_forest_programs",
        "forest_radius_v2": "audit_native_radius",
    }
    paths = [root / k for k in sources]
    a, r, b = paths
    src = [inputs(root / k, "all", s) for k, s in sources.items()]
    (_, draw), (m, scores), (u, rad) = src
    hashes = [digest(p / "all/done.json") for p in paths]
    if (
        u["origin"] != hashes[:2]
        or m["paired"] != digest(paired / "paired.json")
        or m["refs"] != digest(refs)
    ):
        raise ValueError("Unpaired cohort")
    truth = cohort(paired, refs)
    out = root / "native_ease"
    out.mkdir(exist_ok=True)
    part = "first" if first else "all"
    meta = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *sources.values(),
                "solve_chord_cones",
                "close_program_balance",
                "run_free_boundary",
                "score_stitch_program",
            )
        ),
        "origin": hashes,
        "plan": digest(Path("docs/native-ease.md")),
    }
    record_json(out / "protocol.json", meta)
    spec = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", Path(__file__).stem)[1]
    saved = {}
    rows = []
    for i in range(1, 501):
        z = checked(b, rad, i)
        if not z["unseen"] or not any(z["runs"].values()):
            continue
        f = f"case_{i:03d}.json"
        if z["input"] != [draw[f], scores[f]]:
            raise ValueError("Changed selection")
        row = {
            "source": spec,
            "rank": i,
            "input": rad[f],
            **one(checked(a, draw, i), checked(r, scores, i), z, truth[i - 1]),
        }
        if not published:
            record_json(out / f, row)
        saved[f] = digest(out / f)
        if (
            compact(checked(out, saved, i)) != compact(row)
            or f in pilot
            and saved[f] != pilot[f]
        ):
            raise ValueError("Different case")
        rows.append(row)
        if first:
            break
    if not first and (len(rows) != 7 or sum(len(v["scores"]) for v in rows) != 14):
        raise ValueError("Changed selection")
    t = tables(rows)
    if not published:
        finish(out, part, saved, t)
    old, index = inputs(out, part, Path(__file__).stem)
    if old != meta or any(index[f] != d for f, d in saved.items()):
        raise ValueError("Changed receipt")
    for k, table in t.items():
        p = out / part / k
        if (
            p.read_bytes() != render(table)
            or published
            and Path("reports", k).read_bytes() != render(table)
        ):
            raise ValueError("Wrong report")
        print(k, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
