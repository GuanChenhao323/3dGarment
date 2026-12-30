"""Paired comparisons of two generated drawings and their shared control policies."""

import numpy as np

SHARED = ("equal", "length", "procedure")
POLICIES = tuple(f"{a}_{b}" for a in ("geometry", "program") for b in SHARED) + (
    "program_emitted",
)
FLAGS = ("generation_rejected", "relation_rejected", "solver_failed", "no_match", "ok")
METRICS = ("t2", "strict", "verified", "joint", "iou", "f1")
END = "program_emitted"


def validate(v, anchor):
    for k in (
        *FLAGS,
        "t2",
        "strict",
        "verified",
        "joint",
        "own",
        "full_rule",
        "complete",
        "t1_fail",
    ):
        if v[k] not in (0, 1):
            raise ValueError("Nonbinary outcome")
    if any(v[k] != anchor[k] for k in ("n_pred", "n_gt", "matched", "complete")) or v[
        "generation_rejected"
    ] != int(anchor["status"] == "generation_rejected"):
        raise ValueError("Changed input drawing")
    if (
        sum(v[k] for k in FLAGS) != 1
        or v["strict"] != v["t2"] * v["complete"]
        or v["t2"] > v["ok"]
        or v["verified"] > v["strict"]
        or v["joint"] != v["verified"] * v["full_rule"] * v["own"]
    ):
        raise ValueError("Inconsistent control outcome")
    if v["verified"] and any(v[k] for k in ("t1_fail", "lost", "reassigned", "over")):
        raise ValueError("Invalid verification")
    if any(
        not 0 <= v[k] <= 1000000 or (not (v["ok"] or v["no_match"]) and v[k])
        for k in ("iou_ppm", "f1_ppm")
    ):
        raise ValueError("Invalid shape metric")


def effects(data, metric):
    start = "equal" if metric in ("verified", "joint") else "raw"
    levels = [start, *SHARED] if start == "raw" else list(SHARED)
    a = [data["geometry_" + k] for k in levels]
    b = [data["program_" + k] for k in levels]
    end = data[END]
    first = {"drawing": b[0] - a[0]}
    last = {"drawing": b[-1] - a[-1]}
    for j, k in enumerate(levels[1:], 1):
        first[k] = b[j] - b[j - 1]
        last[k] = a[j] - a[j - 1]
    first["emitted"] = last["emitted"] = end - b[-1]
    for path in (first, last):
        if not np.allclose(sum(path.values()), end - a[0], rtol=0, atol=1e-12):
            raise ValueError("Broken paired decomposition")
    for k, v in first.items():
        w = last[k]
        yield ("first", k), v
        yield ("last", k), w
        yield ("average", k), (v + w) / 2
        yield ("interaction", k), v - w
    yield ("total", "geometry_" + start), end - a[0]
    for k in (
        "program_equal",
        "program_length",
        "program_procedure",
        "geometry_procedure",
    ):
        yield ("direct", k), end - data[k]


def summarize(pairs):
    labels = []
    columns = []
    for metric in METRICS:
        data = {}
        for arm in pairs[0]:
            if metric in ("verified", "joint") and arm.endswith("_raw"):
                continue
            if metric in ("iou", "f1") and not arm.endswith("_raw"):
                col = [row[arm][metric + "_ppm"] / 1000000 for row in pairs]
            else:
                col = [row[arm][metric] for row in pairs]
            data[arm] = np.asarray(col, dtype=np.float64)
        for (path, k), v in effects(data, metric):
            labels.append((metric, path, k))
            columns.append(v)
    mat = np.column_stack(columns)
    n = len(mat)
    if not n or not np.isfinite(mat).all():
        raise ValueError("Invalid outcomes")
    rng = np.random.default_rng(1212)
    draws = []
    for _ in range(100):
        counts = np.stack(
            [np.bincount(t, minlength=n) for t in rng.integers(n, size=(100, n))]
        )
        draws.append(counts @ mat / n)
    lower, upper = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
    rows = []
    for (metric, path, step), v, a, b in zip(
        labels, columns, lower, upper, strict=True
    ):
        rows.append(
            {
                "metric": metric,
                "path": path,
                "step": step,
                "n": n,
                "higher": int((v > 0).sum()),
                "lower": int((v < 0).sum()),
                "ties": int((v == 0).sum()),
                "ppm": round(1e6 * float(v.mean())),
                "lo_ppm": round(1e6 * float(a)),
                "hi_ppm": round(1e6 * float(b)),
            }
        )
    return rows
