"""Choose a vector in the deepest intersection of training tolerance boxes."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_gather_vectors import PLAN, load
from paired_program_peers import DEVELOPMENT, archive
from predict_cycle_options import CROSS
from predict_interface_gather import fill
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature
from visual_gather_votes import FEATURES, features

BANK = "df0befbf9936cd3ce3cf0b20cb5d1409e73aae5b0aba53ce6f2dcbe004fd8e5c"
JOINT = ("joint", "length", "visual", "uniform", "shift")
METHODS = ("contour", "median", "image", "pair", "repeat", "marginal", *JOINT)
EPS = 1e-12


def boxes(t, lengths):
    if not (
        np.isfinite(t).all()
        and np.isfinite(lengths).all()
        and (t >= 1.1).all()
        and (lengths >= 0).all()
    ):
        raise ValueError("Invalid interval")
    span = np.divide(
        3 * t, lengths, out=np.full_like(t, np.inf, dtype=float), where=lengths > 0
    )
    return np.maximum(1.1, t - span), t + span


def sweep(lo, hi, w):
    # All observations have nonnegative weights. At least one maximizer
    # occurs at a lower endpoint. A closed upper endpoint still counts.
    points, start = np.unique(lo, return_inverse=True)
    end = points.searchsorted(hi, side="right")
    delta = np.zeros((len(points) + 1, w.shape[1]))
    np.add.at(delta, start, w)
    np.add.at(delta, end, -w)
    scores = delta[:-1].cumsum(0)
    idx = np.argmax(scores >= scores.max(0) - EPS, axis=0)
    return points[idx], scores[idx, np.arange(w.shape[1])]


def normalize(log):
    w = np.exp(log - log.max(axis=0))
    return w / w.sum(axis=0)


def optimize(lo, hi, w):
    """Each column of w gives a separate decision on the same boxes."""
    if (
        lo.shape != hi.shape
        or len(w) != len(lo)
        or (lo > hi).any()
        or (w < 0).any()
        or not np.allclose(w.sum(0), 1)
    ):
        raise ValueError("Invalid boxes or weights")
    n, d = lo.shape
    marg = np.stack([sweep(lo[:, k], hi[:, k], w)[0] for k in range(d)], axis=1)
    initial = np.array(
        [w[((lo <= v) & (v <= hi)).all(1), j].sum() for j, v in enumerate(marg)]
    )
    best = initial.copy()
    chosen = marg.copy()

    def visit(ids, prefix):
        k = len(prefix)
        a, b = lo[ids, k], hi[ids, k]
        if k == d - 1:
            points, scores = sweep(a, b, w[ids])
            for j in np.flatnonzero(scores > best + EPS):
                best[j] = scores[j]
                chosen[j] = [*prefix, points[j]]
            return
        for point in np.unique(a):
            keep = ids[(a <= point) & (b >= point)]
            if np.any(w[keep].sum(0) > best + EPS):
                visit(keep, [*prefix, point])

    if d > 1:
        visit(np.arange(n), [])
    for j, v in enumerate(chosen):
        if abs(w[((lo <= v) & (v <= hi)).all(1), j].sum() - best[j]) > 1e-10:
            raise ValueError("Decision score drift")
    return marg, chosen, initial, best


def index(rows, cases):
    if {i for i, _ in rows}.intersection(c["design_id"] for c in cases):
        raise ValueError("Overlap")
    table = defaultdict(dict)
    for i, (_, groups) in enumerate(rows):
        for a, b, t, d, r, _ in groups:
            table[a, b][i] = (t, d, r)
    return table


def prepare(ops, p, queries, rank):
    groups = defaultdict(list)
    plans = {}
    for j, op in enumerate(ops):
        if op[0] != "gather":
            continue
        _, a, b, t = op
        groups[a[0], b[0]].append(j)
        plans[j] = {
            "length": float(p.edge(tuple(b)).length()),
            "d": float(p.edge(tuple(a)).length()),
            "raw": t,
        }
    rows = []
    for key, slots in sorted(groups.items()):
        queries[key].append((rank, slots))
        items = [plans[j] for j in slots]
        raw = [z["raw"] for z in items]
        for z in items:
            z["values"] = {"shared": median(raw)}
        rows.append(
            {
                "key": list(key),
                "slots": slots,
                "d": sum(z["d"] for z in items),
                "r": sum(z["length"] for z in items),
                "length": max(z["length"] for z in items),
                "raw": raw,
            }
        )
    return rows, plans


def common(rows, table):
    return (
        sorted(set.intersection(*(set(table[tuple(r["key"])]) for r in rows)))
        if rows
        else []
    )


def length_log(sample, design):
    return -0.5 * (((sample - design) / (10 + 0.03 * design)) ** 2).sum(-1)


def decide(rows, plans, table, x, q, rank):
    ids = common(rows, table)
    for row in rows:
        item = plans[row["slots"][0]]
        obs = table[tuple(row["key"])]
        row["support"] = len(obs)
        m = median(row["raw"])
        pair = m
        if len(obs) >= 10:
            z = np.array(list(obs.values()))
            w = normalize(length_log(z[:, 1:], np.array([row["d"], row["r"]])))
            lo, hi = boxes(z[:, 0], np.array(row["length"]))
            pair = float(sweep(lo, hi, w[:, None])[0][0])
        row["values"] = {
            "median": m,
            "image": item["values"]["shared"],
            **dict.fromkeys(("pair", "marginal", *JOINT), pair),
        }
    info = {"common": len(ids), "groups": rows}
    if len(ids) < 10:
        return info
    samples = np.array([[table[tuple(r["key"])][i] for r in rows] for i in ids])
    dist = length_log(
        samples[:, :, 1:], np.array([[r["d"], r["r"]] for r in rows])
    ).mean(1)
    sim = x[ids] @ q[[rank - 1, (rank - 1 + 250) % 500]].T
    image, shift = ((sim - sim.mean(0)) / sim.std(0).clip(0.01)).T
    w = normalize(
        np.column_stack([dist + image, dist, image, np.zeros_like(dist), dist + shift])
    )
    lo, hi = boxes(samples[:, :, 0], np.array([r["length"] for r in rows]))
    marginal, chosen, start, best = optimize(lo, hi, w)
    for k, r in enumerate(rows):
        r["values"].update(
            marginal=float(marginal[0, k]),
            **dict(zip(JOINT, chosen[:, k].tolist(), strict=True)),
        )
    info.update(start=start.tolist(), best=best.tolist())
    return info


def run(data, features_path, val, root, first):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    src = root / "cycle_amounts"
    if (
        seal != DEVELOPMENT
        or digest(src / "all/done.json") != CROSS
        or digest(root / "vector_fit/all/done.json") != BANK
    ):
        raise ValueError("Input drift")
    _, idx = inputs(src, "all", "predict_cycle_amounts")
    table = index(load(data, root), cases)
    bins = {k: [(i, v[0]) for i, v in t.items()] for k, t in table.items()}
    x, q = features(features_path)
    groups, plans, queries = {}, {}, defaultdict(list)
    for i in range(1, 9 if first else 501):
        c = checked(src, idx, i)["geometry"]
        if c is not None:
            p = parse_output(texts["geometry"][i - 1], "geometry")[0]
            groups[i], plans[i] = prepare(c["shape"]["contour"], p, queries, i)
    fill(plans, bins, queries, x, q)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "bank": BANK,
        "features": FEATURES,
        "development": seal,
        "pred": CROSS,
        "numpy": np.__version__,
        "helpers": signature(
            (
                "predict_cycle_amounts",
                "fit_gather_vectors",
                "project_stitch_addresses",
                "draw_port_stream",
                "visual_gather_votes",
                "paired_program_peers",
                "predict_interface_gather",
                "score_stitch_program",
                "predict_cycle_options",
                "mate_image_features",
            )
        ),
    }

    def one(i, name):
        return {
            "input": idx[name],
            "design": cases[i - 1]["design_id"],
            "plan": decide(groups[i], plans[i], table, x, q, i)
            if i in groups
            else None,
        }

    out = root / "vector_predictions"
    rows = archive(out, stamp, first, one)
    valid = [r["plan"] for r in rows if r["plan"] is not None]
    print(
        len(valid),
        sum(len(p["groups"]) for p in valid),
        sum("best" in p for p in valid),
        sum("best" in p and p["best"][0] > p["start"][0] + EPS for p in valid),
        digest(out / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "features_path", "val", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
