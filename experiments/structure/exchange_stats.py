"""Within-target expectations followed by equal target weights."""

import numpy as np

ARMS = ("own", "geometry", "commands", "both")
BINARY = (
    "joint",
    "verified",
    "complete",
    "full_rule",
    "t1_fail",
    "t2",
    "self_pass",
    "valid",
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
)
METRICS = (*BINARY, "iou_ppm", "f1_ppm", "cd_um")
SIZE = {"all": 500, "repeated": 214, "varying": 128, "unseen": 111, "novel": 42}


def means(r):
    z = np.array(
        [[[s[k] for k in METRICS] for s in path] for path in r["paths"]], dtype=float
    )
    if z.shape != (max(1, len(r["peers"]) - 1), 4, len(METRICS)):
        raise ValueError("Failed crossing")
    z[:, :, : len(BINARY)] *= 1e6
    diff = z[:, 0:1] - z[:, 1:]
    # Positive and negative parts before averaging give discordant probabilities on binary outcomes.
    return np.concatenate(
        (z.mean(0), np.maximum(diff, 0).mean(0), np.maximum(-diff, 0).mean(0))
    )


def resample(values, ids):
    groups, idx = np.unique(ids, return_inverse=True)
    n = len(groups)
    counts = np.bincount(idx)
    sums = np.zeros((n, *values.shape[1:]))
    np.add.at(sums, idx, values)
    draws = np.random.default_rng(271).integers(n, size=(10000, n))
    weights = np.stack([np.bincount(v, minlength=n) for v in draws])
    x = weights @ sums.reshape(n, -1) / (weights @ counts)[:, None]
    return np.quantile(x, [0.025, 0.975], axis=0).reshape(2, *values.shape[1:])


def tables(rows):
    summary = []
    comparisons = []
    ci = []
    for g, n in SIZE.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Wrong exchange support")
        ids = [min(r["peers"]) for r in sub]
        if g == "repeated" and len(set(ids)) != 53:
            raise ValueError("Group change")
        x = np.stack([means(r) for r in sub])
        y = x.mean(0)
        base = {
            "group": g,
            "n": n,
            "repeated": sum(r["repeated"] for r in sub),
            "pairs": sum(len(r["peers"]) - 1 for r in sub),
        }
        for a, name in enumerate(ARMS):
            summary.append(
                {
                    **base,
                    "policy": name,
                    **{k: round(y[a, j]) for j, k in enumerate(METRICS)},
                }
            )
        diff = np.concatenate(
            [x[:, 0:1] - x[:, 1:4], (x[:, 0] - x[:, 1] - x[:, 2] + x[:, 3])[:, None]], 1
        )
        if g == "repeated":
            low, high = resample(diff, ids)
        for a, key in enumerate((*ARMS[1:], "interaction")):
            for j, k in enumerate(METRICS):
                row = {
                    "group": g,
                    "contrast": key,
                    "metric": k,
                    "difference": round(diff[:, a, j].mean()),
                }
                if a < 3:
                    comparisons.append(
                        {
                            **row,
                            "positive": round(y[a + 4, j]),
                            "negative": round(y[a + 7, j]),
                        }
                    )
                if g == "repeated":
                    ci.append(
                        {**row, "low": round(low[a, j]), "high": round(high[a, j])}
                    )
    return {
        "layout_exchange.csv": summary,
        "layout_exchange_pairs.csv": comparisons,
        "layout_exchange_intervals.csv": ci,
    }
