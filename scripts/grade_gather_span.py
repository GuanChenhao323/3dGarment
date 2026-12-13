"""Independently rematch every drawing and retain fixed-address gather diagnostics."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_donor_fidelity import addresses
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import family, finish
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, RAW, evaluate
from predict_gather_span import ARMS, RULES, helpers
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_anonymous import inventory
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

ALL = ("base", *ARMS)


def anchored(truth, drawings, proof, rules):
    if drawings["base"]["status"] != "ok":
        return []
    gt, graph = truth
    donors = {
        tuple(v.args["a"]): (tuple(v.args["b"]), v.args["r"])
        for v in graph.constraints
        if v.type == "gather"
    }
    edges = {
        m: parse_output(compact(d["geometry"]), "geometry")[0]
        for m, d in drawings.items()
        if d["status"] == "ok"
    }
    mapping = addresses(edges["base"], proof)
    targets = {pair(*t[1:3]): t for t in proof["ops"]}
    items = []
    for op in expand(drawings["base"]["geometry"], rules["independent"]):
        t = targets.get(pair(*op[1:3]))
        if not t or op[0] != "gather" or t[0] != "gather" or op[1] != t[1]:
            continue
        a, b = map(tuple, t[1:3])
        ga, gb = mapping[a], mapping[b]
        if donors[ga] != (gb, t[3]):
            raise ValueError("Wrong donor")
        target = [gt.edge(k).length() for k in (ga, gb)]
        errors = {
            m: [
                float(p.edge(k).length() - v)
                for k, v in zip((a, b), target, strict=True)
            ]
            for m, p in edges.items()
        }
        items.append({"modal": round(t[3], 5) == 1.1, "errors": errors})
    return items


def assess_case(ref, target, b, old, src):
    truth = reference(ref)
    by = {"base": old["checks"]["independent"]}
    proof = {"base": old["proof"]["independent"]}
    drawings = {"base": b["independent"]["drawing"]}
    if src["rules"] != {k: b["rules"][k] for k in RULES if k in b["rules"]}:
        raise ValueError("Changed rules")
    for m in ARMS:
        d = drawings[m] = src[m]["drawing"]
        exact = int(
            d["status"] == "ok" and contour_key(*structure(d["geometry"])) == target
        )
        sols = src[m]["solutions"]
        # Frozen three-slot evaluator caches identical solutions. Discard the duplicate.
        entry = {
            "drawing": d,
            "solutions": {
                "equal": sols["equal"],
                "measured": sols["equal"],
                "program": sols["independent"],
            },
        }
        scores, traces = evaluate(ref, target, truth, entry, exact)
        by[m] = {
            "raw": scores["raw"],
            "equal": scores["equal"],
            "independent": scores["program"],
        }
        proof[m] = {
            "initial": traces["initial"],
            "equal": traces["equal"],
            "independent": traces["program"],
        }
    items = anchored(truth, drawings, proof["base"]["initial"], src["rules"])
    other = {
        m: int(
            bool(by[m]["raw"]["complete"])
            and family(proof[m]["initial"]["ops"]) == "other"
        )
        for m in ALL
    }
    return {"checks": by, "proof": proof, "other": other, "items": items}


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
                a, b = np.array([v[:, :, j] for _, v in common]).T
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
    pairs = (
        [(m, k, "base", k) for m in ARMS for k in RULES]
        + [(m, "independent", m, "equal") for m in ALL]
        + [("contrast", "independent", "span", "independent")]
    )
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


def run(paired, refs, base, grade, pred, out, first, workers, through):
    part = "first" if first else "all"
    if through and (first or not 8 <= through <= 500):
        raise ValueError("Bad partial run")
    n = through or (8 if first else 500)
    _, bf = prior(base)
    old, gf = inputs(grade, "all", "grade_receiver")
    if through:
        cfg = read(pred / "protocol.json")
        pf = {
            f"case_{i:03d}.json": digest(pred / f"case_{i:03d}.json")
            for i in range(1, n + 1)
        }
    else:
        cfg, pf = inputs(pred, part, "predict_gather_span")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(pf) != n
        or old["refs"] != digest(refs)
        or cfg["code"] != digest(Path(__file__).with_name("predict_gather_span.py"))
        or cfg["helpers"] != helpers()
        or cfg["base"] != digest(base / "all/done.json")
        or cfg["paired"] != digest(paired / "paired.json")
        or (cfg["small"] and not first)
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
    if through:
        print("cached", len(rows), flush=True)
        return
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
    ap.add_argument("--through", type=int, default=0)
    run(**vars(ap.parse_args()))
