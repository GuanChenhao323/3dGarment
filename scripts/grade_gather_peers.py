"""Evaluate gather exchanges under fixed positions, pairing and role predictions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_direct_feasibility import solve
from audit_gather_conflicts import merge
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_direct_control import aggregate
from grade_inverse_gather import same_roles
from grade_port_stream import FIELDS, METRICS, RAW, check
from grade_receiver import COLUMNS, local
from grade_stitch_vertex import as_trace, sealed
from guard_cut_geometry import failures
from predict_gather_peers import helpers
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, assess, grade, mapping_of
from scipy.stats import rankdata
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_gather_peers import EPS, MODES

from sewable.gen.stitch_program import compact, expand

OLD = ("equal", "program_fixed", "independent")
ALL = OLD + MODES
TESTS = (
    ("peers", "single"),
    ("peers", "shuffled"),
    *((m, b) for m in MODES for b in OLD),
)
FIELDS_COMPARE = (*METRICS, "over", "fixed", "harmed")


def confirmed(truth, ops):
    lut = {pair(*t[1:3]): t for t in truth if t[0] == "gather"}
    out = {}
    for i, t in enumerate(ops):
        if t[0] != "gather":
            continue
        v = lut.get(pair(*t[1:3]))
        if v and tuple(t[1]) == tuple(v[1]):
            out[i] = v
    return out


def association(graph, ops, truth):
    slots = [i for i, t in enumerate(ops) if t[0] == "gather"]
    if not slots:
        if graph:
            raise ValueError("Unexpected graph")
        return []
    n = len(slots)
    if (
        slots != graph["slots"]
        or sorted(graph["shuffle"]) != list(range(n))
        or graph["pairs"] != [[i, j] for i in range(n) for j in range(i + 1, n)]
    ):
        raise ValueError("Wrong peer graph")
    confirmed_ops = confirmed(truth, ops)
    prob = np.zeros((n, n))
    for (i, j), v in zip(graph["pairs"], graph["scores"], strict=True):
        if not 0 <= v <= 1:
            raise ValueError("Invalid probability")
        prob[i, j] = prob[j, i] = v
    out = []
    for i, j in graph["pairs"]:
        a, b = slots[i], slots[j]
        if a not in confirmed_ops or b not in confirmed_ops:
            continue
        r, s = confirmed_ops[a][3], confirmed_ops[b][3]
        u, v = ops[a][3], ops[b][3]
        x, y = graph["shuffle"][i], graph["shuffle"][j]
        out.append(
            [
                int(abs(1 / r - 1 / s) <= EPS),
                float(prob[i, j]),
                float(prob[x, y]),
                -abs(1 / u - 1 / v),
                int(n >= 3),
            ]
        )
    return out


def auc(y, v):
    m = int(sum(y))
    if not 0 < m < len(y):
        return -1
    return round(
        1e6
        * (rankdata(v)[np.asarray(y, dtype=bool)].sum() - m * (m + 1) / 2)
        / (m * (len(y) - m))
    )


def ranking(rows):
    table = []
    for subset in ("all", "three"):
        data = [p for r in rows for p in r["links"] if subset == "all" or p[-1]]
        if not data:
            continue
        labels = np.array([p[0] for p in data])
        for k, m in enumerate(("learned", "permuted", "point_gap"), 1):
            table.append(
                {
                    "n": len(rows),
                    "subset": subset,
                    "method": m,
                    "pairs": len(data),
                    "same": int(labels.sum()),
                    "auc_ppm": auc(labels, [p[k] for p in data]),
                }
            )
    return table


def diagnostics(p, entry, src, old, truth, rules, result):
    obj = entry["drawing"]["geometry"]
    baseline = expand(obj, rules["independent"])
    result["links"] = association(src["graph"], baseline, truth)
    chosen = confirmed(truth, baseline)
    targets = [v for v in chosen.values() if round(v[3], 5) != 1.1]
    feasible = old["diag"]["independent"]["reference"]
    result["reference"] = feasible
    for m in ALL:
        ops = expand(obj, rules[m])
        solution = (entry if m in OLD else src)["solutions"][m]
        joint = 0
        if result["other"] and feasible:
            if m in OLD:
                joint = old["diag"]["independent"]["by"][m]["feasible"]
            else:
                joint, witness = solve(p, merge(truth, ops))
                result["proof"][m + "_joint"] = witness
                joint = joint["feasible"]
        info = result["extra"][m]
        info["joint"] = joint
        if solution["status"] != "ok":
            info["missing"] = len(targets)
            continue
        q = restore(p, **solution["step"])
        info["passes"] = sum(int(residual(q, t) <= 3) for t in targets)
        info["all_requests"] = int(
            result["other"]
            and bool(targets)
            and m != "equal"
            and result["local"][m]["within"] == len(targets)
        )
        info["own_misses"] = sum(
            int(residual(q, t) > 3) for t in ops if t[0] == "gather"
        )
        if m != "equal" and len(targets) != result["local"][m]["eligible"]:
            raise ValueError("Lost target")


EXTRA = ("passes", "joint", "missing", "all_requests", "own_misses")


def case(ref, base, old, src):
    entry = base["independent"]
    d = entry["drawing"]
    prior_scores = old["checks"]["independent"]
    stats = {k: prior_scores[k] for k in ("raw", *OLD)}
    raw = stats["raw"]
    detail = {}
    diag = {m: dict.fromkeys(COLUMNS, 0) for m in ALL}
    result = {"stats": stats, "local": diag, "proof": detail, "other": 0, "proposed": 0}
    result.update(
        links=[], reference=0, extra={m: dict.fromkeys(EXTRA, 0) for m in ALL}
    )
    if d["status"] != "ok":
        if raw["valid"] or src["rules"] or not stats["equal"]["generation_rejected"]:
            raise ValueError("Wrong rejection")
        for m in MODES:
            if src["solutions"][m] != {"status": "generation_rejected"}:
                raise ValueError("Rejected design rescued")
            stats[m] = stats["equal"]
        return result
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    tr = as_trace(old["proof"]["independent"]["initial"])
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    rules = {**{m: base["rules"][m] for m in OLD}, **src["rules"]}
    same_roles([rules[k] for k in ALL[1:]])
    result["other"] = int(
        raw["complete"] and old["diag"]["independent"]["family"] == "other"
    )
    result["proposed"] = sum(bool(c) for c in rules["independent"])
    cache = {
        compact(entry["solutions"][m]): (stats[m], old["proof"]["independent"][m])
        for m in OLD
    }
    issues = ctx = None
    for m in MODES:
        ev = src["solutions"][m]
        key = compact(ev)
        if key not in cache:
            if issues is None:
                issues = failures(p)
            r, q = assess(p, ev, tr, raw, issues)
            r.update(dict.fromkeys(FINAL, 0))
            proof = None
            if r["valid"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                values, proof = grade(q, ctx, tr, r)
                r.update(values, exact_verified=exact * values["verified"])
            cache[key] = r, proof
        stats[m], detail[m] = cache[key]
    for m in ALL:
        check(stats[m], raw, exact)
        diag[m] = local(p, tr["oracle"], expand(obj, rules[m]))
        if m in OLD and any(
            old["diag"]["independent"]["by"][m][k] != v for k, v in diag[m].items()
        ):
            raise ValueError("Wrong reference replay")
    if len({diag[m]["eligible"] for m in ALL[1:]}) != 1:
        raise ValueError("Changed eligibility")
    diagnostics(p, entry, src, old, tr["oracle"], rules, result)
    return result


def summarize(rows):
    totals = []
    effects = []
    for tag, g in groups(rows):
        raw = aggregate([r["stats"]["raw"] for r in g], RAW)
        for m in ALL:
            totals.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **{"raw_" + k: v for k, v in raw.items()},
                    **aggregate([r["stats"][m] for r in g], FIELDS),
                    **{k: sum(r["local"][m][k] for r in g) for k in COLUMNS},
                    **{k: sum(r["extra"][m][k] for r in g) for k in EXTRA},
                    "reference": sum(r["reference"] for r in g),
                    "proposed": sum(r["proposed"] for r in g),
                    "other_complete": sum(r["other"] for r in g),
                    "other_verified": sum(
                        r["other"] * r["stats"][m]["verified"] for r in g
                    ),
                }
            )
        for a, b in TESTS:
            delta = np.array(
                [
                    [r["stats"][a][k] - r["stats"][b][k] for k in FIELDS_COMPARE]
                    for r in g
                ],
                float,
            )
            for j, k in enumerate(FIELDS_COMPARE):
                if k.endswith("_ppm"):
                    delta[:, j] /= 1e6
            for k, z, ci in zip(FIELDS_COMPARE, delta.T, interval(delta), strict=True):
                effects.append(effect(tag, a, b, k, z, ci))
    result = {"summary.csv": totals, "pairs.csv": effects}
    ranked = ranking(rows)
    if ranked:
        result["associations.csv"] = ranked
    if len(rows) == 500:
        for t in totals:
            if t["support"] == "total" and (
                t["reference"] != 21
                or t["other_complete"] != 57
                or (t["method"] != "equal" and t["eligible"] != 711)
            ):
                raise ValueError("Changed reference support")
    return result


def grade_one(task):
    ref, base, old, src, f, meta = task
    if not f.exists():
        r = case(ref, base, old, src)
        record_json(f, json.loads(compact({**meta, **r})))
    row = read(f)
    if any(row[k] != v for k, v in meta.items()):
        raise ValueError("Changed input")
    del row["proof"]
    return row, f.name, digest(f)


def run(paired, refs, base, baseline, pred, out, first, workers, through):
    part = "first" if first else "all"
    n = 8 if first else 500
    bm, bf = prior(base)
    gm, gf = inputs(baseline, "all", "grade_receiver")
    pm = read(pred / "protocol.json")
    if through:
        if first or not 8 <= through <= 500:
            raise ValueError("Invalid prefix")
        n = through
        pf = {
            f"case_{i:03d}.json": digest(pred / f"case_{i:03d}.json")
            for i in range(1, n + 1)
        }
    else:
        pf = sealed(pred, part)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or (pm["small"] and not first)
        or pm["helpers"] != helpers()
        or pm["code"] != digest(Path(__file__).with_name("predict_gather_peers.py"))
        or not bm["paired"] == pm["paired"] == digest(paired / "paired.json")
        or len(pf) != n
        or gm["refs"] != digest(refs)
        or gm["input"] != digest(base / "protocol.json")
        or not read(baseline / "input_all.json")["input"]
        == pm["base"]
        == digest(base / "all/done.json")
        or any(digest(Path("sewable/eval") / k) != h for k, h in gm["checks"].items())
    ):
        raise ValueError("Unpaired files")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    (
                        "predict_gather_peers",
                        "grade_receiver",
                        "audit_direct_feasibility",
                        "audit_gather_conflicts",
                        "free_boundary_lengths",
                        "train_gather_peers",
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
    if not through:
        record_json(
            out / f"input_{part}.json",
            {"source": stamp, "input": digest(pred / part / "done.json")},
        )
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        src = checked(pred, pf, i)
        old = checked(baseline, gf, i)
        if not src["base"] == old["input"] == bf[f.name]:
            raise ValueError("Changed input drawing")
        tasks.append(
            (
                ref,
                checked(base, bf, i),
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
    if not through:
        finish(out, part, files, summarize(rows))
    else:
        print("cached", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "baseline", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--through", type=int, default=0)
    run(**vars(ap.parse_args()))
