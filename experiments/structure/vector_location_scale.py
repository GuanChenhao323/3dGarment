"""Independent rooted enumeration of costs, joint eligibility and endpoint bottlenecks."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from experiments.structure import vector_seam_location as src

old = src.old
exact = src.exact
metrics = src.metrics
rule = src.rule
INF = float("inf")


def minimize(matrix):
    # prohibit missing component matches without relying on exceptions
    safe = np.where(np.isfinite(matrix), matrix, 0)
    rows, cols = linear_sum_assignment(
        np.where(np.isfinite(matrix), matrix, 1.0 + safe.sum())
    )
    return float(matrix[rows, cols].sum())


def bottleneck(matrix):
    levels = np.unique(matrix)
    lo, hi = -1, len(levels) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        r, c = linear_sum_assignment((matrix > levels[mid]).astype(int))
        if np.all(matrix[r, c] <= levels[mid]):
            hi = mid
        else:
            lo = mid
    return float(levels[hi])


def parts(a, b):
    l, r = [src.bench.components(exact.packed(t)) for t in (a, b)]
    if {k: len(v) for k, v in l.items()} != {k: len(v) for k, v in r.items()}:
        raise ValueError("Incorrect topology")
    for key, group in l.items():

        def visit(group=group, targets=r[key]):
            for i, roots in enumerate(group):
                for j, options in enumerate(targets):
                    for dest in options:
                        p = {}
                        m = {}
                        for (u, s), (v, t) in zip(roots[0], dest, strict=True):
                            if p.setdefault(u, v) != v:
                                raise ValueError("Split panel")
                            if a[0][u]:
                                m[a[0][u][s]] = b[0][v][t]
                        yield i, j, p, m

        yield len(group), visit()


def shapes(pattern):
    out = {}
    for k, panel in pattern.panels.items():
        outline = metrics.panel_outline(panel)
        center = metrics.polygon_centroid(outline)
        out[k] = metrics.resample_closed(outline - center)
        for j, e in enumerate(panel.edges):
            out[k, j] = (
                np.array([np.asarray(e.point(i / 15.0)).reshape(2) for i in range(16)])
                - center
            )
    return out


def symmetric(x, y):
    # Direct distances on edge samples, k-d trees on longer outlines.
    if len(x) > 16:
        return metrics.chamfer_2d(x, y)
    d = cdist(x, y)
    return float((d.min(0).mean() + d.min(1).mean()) * 0.5)


def residual(d, r, kind, t):
    if kind == "seam_equal":
        return abs(d - r)
    if kind == "ease":
        return max(0.0, r - d, d / (1 + t) - r)
    if kind == "gather":
        return abs(d / t - r)
    raise ValueError("Unknown kind")


def check(a, labels, q, ops, m):
    good = fit = True
    for u, w in m.items():
        v = a[2][u][0]
        if v < u:
            continue
        kind, donor, t, r = labels[rule.pair(w, m[v])]
        x, y = (u, v) if w == donor else (v, u)
        request = ops[rule.pair(u, v)]
        if kind != request[0] or (
            kind != "seam_equal"
            and (
                tuple(request[1]) != x
                or abs(request[3] - t) * r / (t + (kind == "ease")) > 3
            )
        ):
            good = False
        d, h = q.edge(x).length(), q.edge(y).length()
        if residual(d, h, kind, t) > 3:
            fit = False
    return good, fit


def audit(raw, codes, row, ref):
    entry = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    obj = entry["drawing"]["geometry"]
    p = old.parse_output(old.compact(obj), "geometry")[0]
    q = old.restore(p, **entry["solution"]["step"])
    gt, truth = old.reference(ref)
    labels = rule.expected(gt, truth)
    ops = {
        rule.pair(*c[1:3]): c for c in old.expand(obj, codes["policies"]["interval"])
    }
    a, b = map(src.graph.system, (p, gt))
    x, y, z = map(shapes, (p, q, gt))

    def price(panels, m, d):
        return sum(symmetric(d[u], z[v]) for u, v in panels.items()) + sum(
            symmetric(d[u], z[v]) / len(a[0][u[0]]) for u, v in m.items()
        )

    def worst(m, d):
        return max(
            (
                float(np.linalg.norm(d[u][i] - z[v][i]))
                for u, v in m.items()
                for i in (0, -1)
            ),
            default=0.0,
        )

    totals = np.zeros(2)
    maxima = np.zeros(4)
    for n, visits in parts(a, b):
        arrays = np.full((6, n, n), INF)
        for i, j, panels, m in visits:
            good, fit = check(a, labels, q, ops, m)
            high = max(worst(m, x), worst(m, y))
            values = [
                price(panels, m, x),
                price(panels, m, y),
                high,
                high if good else INF,
                high if fit else INF,
                high if good and fit else INF,
            ]
            arrays[:, i, j] = np.minimum(arrays[:, i, j], values)
        totals += [minimize(c) for c in arrays[:2]]
        maxima = np.maximum(maxima, [bottleneck(c) for c in arrays[2:]])
    if np.max(np.abs(totals - row["price"])) > 1e-7:
        raise ValueError("Different best price")
    for j, (key, name, d, peak) in enumerate(
        (("entry", "panels", x, "before"), ("exit", "post_panels", y, "after"))
    ):
        m = {tuple(u): tuple(v) for u, v in row[key]}
        if (
            not src.graph.signed(a, b, row[name], m)
            or abs(price(row[name], m, d) - totals[j]) > 1e-7
            or abs(worst(m, d) - row[peak]) > 1e-7
        ):
            raise ValueError("Wrong returned assignment")
    result = {}
    for key, v in zip(("order", "rules", "length", "both"), maxima, strict=True):
        if np.isfinite(v) != bool(row["upper"][key]):
            raise ValueError("Upper bound mismatch")
        result[key] = float(v) if np.isfinite(v) else None
    if row["joint"] and maxima[3] > max(row["before"], row["after"]) + 1e-7:
        raise ValueError("Missed stable success")
    if not row["stable"]:
        raise ValueError("Unstable map")
    m = {tuple(u): tuple(v) for u, v in row["entry"]}
    target = points(z, m.values())
    return {
        "minimum": result,
        "raw": separate(points(x, m), target),
        "final": separate(points(y, m), target),
    }


def points(d, keys):
    return np.stack([d[k][[0, -1]] for k in keys])


def disk(x, y, h):
    lo = 0.0
    hi = INF
    for a, b in zip(x.reshape(-1, 2), y.reshape(-1, 2), strict=True):
        r = a @ a
        if r == 0:
            if b @ b > h * h:
                return None
            continue
        center = (a @ b) / r
        offset = b - center * a
        width = h * h - offset @ offset
        if width < -1e-8:
            return None
        span = np.sqrt(max(width, 0.0) / r)
        lo = max(lo, center - span)
        hi = min(hi, center + span)
        if lo > hi + 1e-12:
            return None
    scale = lo if not np.isfinite(hi) else (lo + hi) * 0.5
    if scale < 0 or np.linalg.norm(x * scale - y, axis=-1).max() > h + 1e-7:
        raise ValueError("Invalid scale witness")
    return float(scale)


def separate(x, y):
    error = x - y
    d = np.linalg.norm(error, axis=-1)
    sse = np.sum(d * d)
    mid = 2 * np.sum(error.mean(axis=1) ** 2)
    chord = 0.5 * np.sum(np.diff(error, axis=1) ** 2)
    if not np.isclose(mid + chord, sse, rtol=1e-11):
        raise ValueError("Broken decomposition")
    r = np.sum(x * x)
    scale = max(0.0, float(np.sum(x * y) / r)) if r else 1.0
    post = np.sum((scale * x - y) ** 2)
    if post > sse + 1e-6:
        raise ValueError("Bad fit")
    return {
        "n": int(d.size),
        "rms": float(np.sqrt(sse / d.size)),
        "fitted": float(np.sqrt(post / d.size)),
        "scale": scale,
        "removed": float(1 - post / sse) if sse else 0.0,
        "mid": float(mid / sse) if sse else 0.0,
        "near10": int((d <= 10).sum()),
        "near20": int((d <= 20).sum()),
        "witness": disk(x, y, 20.0),
    }


def groups(row):
    return {
        "matched": row["oriented"],
        "original": row["original"],
        "merged_only": row["runs"] and not row["original"],
        "extra": row["remaining"] and row.get("joint", 0),
        "unseen": row["unseen"] and row["oriented"],
        "novel": row["novel"] and row["oriented"],
    }


def tables(rows):
    limits = []
    scores = []
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Different population")
    for g, n in (
        ("matched", 301),
        ("original", 87),
        ("merged_only", 10),
        ("extra", 12),
        ("unseen", 29),
        ("novel", 4),
    ):
        group = [r["result"] for r in rows if r["groups"][g]]
        if len(group) != n:
            raise ValueError("Different group")
        for k in ("order", "rules", "length", "both"):
            v = [z["minimum"][k] for z in group if z["minimum"][k] is not None]
            limits.append(
                {
                    "group": g,
                    "n": n,
                    "requires": k,
                    "possible": len(v),
                    "median_um": round(1000 * np.median(v)) if v else "none",
                    **{f"within{h}": sum(i <= h for i in v) for h in src.LIMITS},
                }
            )
        for k in ("raw", "final"):
            seq = [r[k] for r in group]
            total = sum(z["n"] for z in seq)
            summary = {
                "group": g,
                "n": n,
                "stage": k,
                "endpoints": total,
                "near10": sum(z["near10"] for z in seq),
                "near20": sum(z["near20"] for z in seq),
                "can20": sum(z["witness"] is not None for z in seq),
            }
            for t in ("rms", "fitted", "scale", "mid", "removed"):
                unit = "um" if t in ("rms", "fitted") else "ppm"
                q = np.quantile([z[t] for z in seq], [0.25, 0.5, 0.75])
                for a, b in zip(("q25", "q50", "q75"), q, strict=True):
                    summary[f"{t}_{a}_{unit}"] = round(
                        float(b) * (1000 if unit == "um" else 1e6)
                    )
            scores.append(summary)
    return {"location_bounds.csv": limits, "location_scale.csv": scores}


SOURCE = "8ea74b129094944cd15c168f96ccf2aee33d178e2812f81d3b031eeca2484bc3"
STUDY = "vector_location_scale"
SPEC = Path("docs/vector-location-scale.md")


def run(root, paired, refs, published):
    old.private(root)
    paths = {k: src.ARCHIVES[k] for k in ("draw", "joint_ease")}
    paths[src.STUDY] = SOURCE
    archives = [
        (root / k, old.old.src.orig.bind(root / k, h)) for k, h in paths.items()
    ]
    if (
        digest(paired / "geometry.val.jsonl") != old.old.src.IMAGES
        or digest(refs) != read(root / src.STUDY / "protocol.json")["refs"]
    ):
        raise ValueError("Wrong split")
    targets = old.cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paths": paths,
        "refs": digest(refs),
        "helpers": [
            digest(Path(m.__file__))
            for m in (src, src.graph, src.bench, metrics, old, rule)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            raw, codes, row = [old.checked(d, f, i) for d, f in archives]
            deps = [f[key] for _, f in archives]
            if deps[:2] != row["input"][:2]:
                raise ValueError("Unpaired")
            result = audit(raw, codes, row, targets[i - 1]) if row["oriented"] else None
            rows.append(
                {"rank": i, "input": deps, "groups": groups(row), "result": result}
            )
            if i % 50 == 0:
                print(i, flush=True)
        exact.prev.p.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
