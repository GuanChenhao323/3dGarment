"""Measure the resolution of frozen amount predictions with matched alternatives."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
from check_plan_evidence import render
from fit_gather_vectors import load as bank
from fit_internal_arcs import ARMS, SEED, load
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

SCORE = "20b68ee963ba6d43674dd8f463219369b1d2bf5735c9049ae42a49198c609d0f"
PLAN = Path("docs/internal-separation.md")
BANDS = ("near", "middle", "far")


def band(t, r, v, s):
    if t > v:
        t, r, v, s = v, s, t, r
    if min(r, s) <= 0 or t + 3 * t / r >= v - 3 * v / s:
        return None
    ratio = v / t
    return (
        BANDS[0]
        if ratio <= 1.10 + 1e-12
        else BANDS[1]
        if ratio <= 1.25 + 1e-12
        else BANDS[2]
    )


def pairs(ids, keys, y):
    groups = defaultdict(list)
    for j, k in enumerate(keys):
        groups[k].append(j)
    options = {b: {} for b in BANDS}
    for k in sorted(groups):
        for a, b in combinations(groups[k], 2):
            if ids[a] >= ids[b]:
                raise ValueError("Expected unique groups in file order")
            z = band(*y[a, :2], *y[b, :2])
            if z:
                options[z].setdefault((int(ids[a]), int(ids[b])), (a, b))
    result = {}
    for z, edges in options.items():
        g = nx.Graph()
        g.add_nodes_from(sorted(set(ids.tolist())))
        g.add_edges_from(sorted(edges))
        matching = nx.max_weight_matching(g, maxcardinality=True)
        result[z] = [list(edges[k]) for k in sorted(tuple(sorted(e)) for e in matching)]
    return result


def credit(a):
    return np.where(abs(a) <= 1e-12, 0.5, (a > 0).astype(float))


def paired_metrics(values, y, match):
    a, b = np.array(match).T
    t, v = np.log(y[a, 0]), np.log(y[b, 0])
    p, q = np.log(values[a]), np.log(values[b])
    first = credit(abs(p - v) - abs(p - t))
    second = credit(abs(q - t) - abs(q - v))
    return {"choice": (first + second) / 2, "order": credit((p - q) * np.sign(t - v))}


def resolution(ids, y, v):
    _, j = np.unique(ids, return_inverse=True)
    n = np.bincount(j)
    nonmodal = np.bincount(j[abs(y[:, 0] - 1.1) > 1e-6], minlength=len(n)) > 0
    logerr = abs(np.log(v / y[:, 0]))
    mmerr = abs(v - y[:, 0]) * y[:, 1] / y[:, 0]

    def maximum(x):
        a = np.zeros(len(n))
        np.maximum.at(a, j, x)
        return a[nonmodal]

    a, b = maximum(mmerr), maximum(logerr)
    return {
        "max_mm": a,
        "max_log": b,
        "mean_log": (np.bincount(j, weights=logerr) / n)[nonmodal],
        **{f"mm{k}": (a <= k).astype(float) for k in (3, 10, 30)},
        **{f"factor{k}": (b <= np.log(1 + k / 100)).astype(float) for k in (5, 10, 25)},
    }


def contrasts(scores, w, label):
    out = []
    for metric in next(iter(scores.values())):
        for arm in ARMS:
            if arm.endswith("_dark"):
                continue
            for control in (arm.split("_")[0] + "_dark", arm + "_shift"):
                d = scores[arm][metric] - scores[control][metric]
                lo, hi = np.percentile(w @ d / len(d), [2.5, 97.5])
                out.append(
                    {
                        "stratum": label,
                        "metric": metric,
                        "method": arm,
                        "control": control,
                        "n": len(d),
                        "difference": round(float(d.mean()), 7),
                        "lo": round(float(lo), 7),
                        "hi": round(float(hi), 7),
                    }
                )
    return out


def tables(ids, keys, y, values, first):
    rng = np.random.default_rng(SEED)

    def bootstrap(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)

    data = {m: resolution(ids, y, v) for m, v in values.items()}
    n = len(data["mass_full"]["mm3"])
    if not first and n != 646:
        raise ValueError("Different subset")
    widths = []
    for k, v in data.items():
        widths.append(
            {
                "method": k,
                "n": n,
                **{
                    m: round(float(x.mean()), 7)
                    if m.startswith(("max", "mean"))
                    else int(x.sum())
                    for m, x in v.items()
                },
            }
        )
    effects = contrasts(data, bootstrap(n), "designs")
    assignments = pairs(ids, keys, y)
    decisions = []
    for label, matches in assignments.items():
        n = len(matches)
        if n == 0:
            if first:
                continue
            raise ValueError("No pairs")
        ia, ib = np.array(matches).T
        mid = np.log(y[ia, 0] * y[ib, 0]) / 2
        separation = np.abs(np.log(y[ia, 0] / y[ib, 0]))
        data = {m: paired_metrics(v, y, matches) for m, v in values.items()}
        for k, v in data.items():
            decisions.append(
                {
                    "stratum": label,
                    "pairs": n,
                    "median_log_midpoint": round(float(np.median(mid)), 7),
                    "median_ratio": round(float(np.exp(np.median(separation))), 7),
                    "method": k,
                    **{m: round(float(x.mean()), 7) for m, x in v.items()},
                }
            )
        effects.extend(contrasts(data, bootstrap(n), label))
    reports = {"arcres_widths.csv": widths, "arcres_effects.csv": effects}
    if decisions:
        reports["arcres_pairs.csv"] = decisions
    return assignments, reports


def run(data, root, first, published):
    d, m, split = load(root, first)
    s = root / "arc_internal_grade" / ("first" if first else "all")
    proof = read(s / "done.json")
    if (
        proof["training"] != digest(d / "done.json")
        or proof["predictions"] != digest(s / "predictions.npz")
        or (not first and digest(s / "done.json") != SCORE)
    ):
        raise ValueError("Changed grade")
    rows = bank(data, root, first)
    if [a for a, _ in rows] != read(d / "roster.json")["names"]:
        raise ValueError("Changed roster")
    with np.load(d / "groups.npz", allow_pickle=False) as f:
        ix = np.flatnonzero(np.isin(f["ids"], split["check"]))
        ids = f["ids"][ix]
        y = f["y"][ix]
    keys = []
    for i in sorted(split["check"]):
        for a, b, t, _, _, k in rows[i][1]:
            if ids[len(keys)] != i or y[len(keys), 0] != t:
                raise ValueError("Changed group")
            keys.append((a, b, k))
    if len(keys) != len(y):
        raise ValueError("Wrong group count")
    values = {}
    grid = np.array(m["grid"])
    with np.load(s / "predictions.npz", allow_pickle=False) as f:
        for arm in ARMS:
            epoch = m["models"][arm]["chosen"]
            for method in (arm,) if arm.endswith("_dark") else (arm, arm + "_shift"):
                values[method] = grid[f[f"{method}_{epoch}_index"][:, 0]]
    assignments, reports = tables(ids, keys, y, values, first)
    out = root / "arc_resolution" / ("first" if first else "all")
    info = {
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "score": digest(s / "done.json"),
        "networkx": nx.__version__,
        "helpers": signature(
            (
                "fit_internal_arcs",
                "grade_internal_arcs",
                "fit_gather_vectors",
                "check_plan_evidence",
            )
        ),
        "tables": {},
    }
    if not published:
        if not first and read(out.parent / "first/done.json")["code"] != info["code"]:
            raise ValueError("Pilot mismatch")
        out.mkdir(parents=True, exist_ok=True)
        record_json(out / "matches.json", assignments)
    if assignments != read(out / "matches.json"):
        raise ValueError("Pairing drift")
    info["matches"] = digest(out / "matches.json")
    for k, table in reports.items():
        if not published:
            with (out / k).open("xb") as fd:
                fd.write(render(table))
        if render(table) != (out / k).read_bytes() or (
            published and render(table) != (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Table mismatch")
        info["tables"][k] = digest(out / k)
        if not first and not published:
            print(k, digest(out / k))
    if published:
        if info != read(out / "done.json"):
            raise ValueError("Changed receipt")
        print("Recomputed resolution and alternatives")
    else:
        record_json(out / "done.json", info)
        print([len(z) for z in assignments.values()], digest(out / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
