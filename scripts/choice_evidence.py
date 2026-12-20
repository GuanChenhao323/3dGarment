"""Candidate-level summaries and a conditional selector fitted only on informative lists."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

SIZE = ("rank", "panels", "stitches", "panel_error", "stitch_error")
SUMMARY = ("fine", "graph", "presence", "worst", "violations", "prob")
FEATURES = (
    SIZE
    + ("cost",)
    + tuple(
        f"{a}_{b}_{c}"
        for a in ("all", "conflicts")
        for b in ("panels", "links")
        for c in SUMMARY
    )
)
MODES = {"size": SIZE, "cost": ("rank", "cost"), "full": FEATURES, "shuffle": FEATURES}


def describe(dec, z, candidates):
    if not candidates:
        return np.empty((0, len(FEATURES)))
    fine, broad = dec.costs(z)
    prob = np.exp(-fine)
    prob /= np.add.reduceat(prob, dec.offsets[:-1])[dec.groups]
    active = (dec.ind != dec.offsets[:-1][dec.groups]).astype(int)
    labels = dec.groups * 2 + active
    lp = np.full(2 * len(dec.keys), -np.inf)
    np.logaddexp.at(lp, labels, -fine)
    presence = lp.reshape(-1, 2).max(1)[dec.groups] - lp[labels]
    exp_panel, exp_stitch = [
        (prob * dec.classes)[g].sum() for g in (dec.is_panel, ~dec.is_panel)
    ]
    mat = np.array([dec.offsets[:-1] + c["picks"] for c in candidates])
    if (mat < dec.offsets[:-1]).any() or (mat >= dec.offsets[1:]).any():
        raise ValueError("Option index outside its group")
    diff = (mat != mat[0]).any(0)
    result = []
    for j, (ids, c) in enumerate(zip(mat, candidates, strict=True)):
        plan = dec.unpack(ids, fine, broad)
        if plan["actions"] != c["actions"] or abs(c["fine"] - plan["fine"]) > 1e-5:
            raise ValueError("Different image logits or options")
        n, s = [dec.classes[ids[g]].sum() for g in (dec.panels, ~dec.panels)]
        row = [j, n, s, abs(n - exp_panel), abs(s - exp_stitch), plan["fine"]]
        for scope in (np.ones_like(diff), diff):
            for groups in (dec.panels, ~dec.panels):
                a = ids[scope & groups]
                row.extend(
                    (
                        fine[a].sum(),
                        broad[a].sum(),
                        presence[a].sum(),
                        fine[a].max(initial=0),
                        np.count_nonzero(fine[a] > 0),
                        prob[a].sum(),
                    )
                )
        result.append(row)
    x = np.array(result, dtype=float)
    if x.shape != (len(candidates), len(FEATURES)) or not np.isfinite(x).all():
        raise ValueError("Invalid summaries")
    return x


def loss(w, x, valid, target):
    z = np.where(valid, x @ w, -np.inf)
    logz = logsumexp(z, axis=1, keepdims=True)
    p = np.exp(z - logz)
    value = (logz[:, 0] - (np.where(valid, z, 0) * target).sum(1)).sum() + 0.5 * w @ w
    grad = w + np.einsum("ij,ijk->k", p - target, x)
    return value, grad


def indices(mode):
    return [FEATURES.index(k) for k in MODES[mode]]


def fit(examples, mode):
    data = [(x, y) for x, y in examples if 0 < sum(y) < len(y)]
    if not data:
        raise ValueError("No informative list")
    idx = indices(mode)
    width = max(len(y) for x, y in data)
    X = np.zeros((len(data), width, len(idx)))
    target = np.zeros(X.shape[:2])
    valid = np.zeros_like(target, dtype=bool)
    rng = np.random.default_rng(1212)
    for i, (x, y) in enumerate(data):
        if x.shape != (len(y), len(FEATURES)) or not set(y) <= {0, 1}:
            raise ValueError("Wrong training labels")
        v = x[:, idx]
        X[i, : len(y)] = v - v.mean(0)
        t = np.asarray(y, dtype=float)
        if mode == "shuffle":
            t = rng.permutation(t)
        target[i, : len(y)] = t / t.sum()
        valid[i, : len(y)] = True
    scale = np.sqrt((X * X).sum((0, 1)) / valid.sum()).clip(min=0.001)
    X /= scale
    res = minimize(
        loss,
        np.zeros(len(idx)),
        args=(X, valid, target),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 2000, "maxcor": 40},
    )
    if not res.success or np.max(np.abs(res.jac)) > 1e-4 or not np.isfinite(res.fun):
        raise ValueError(
            f"Selector convergence {res.message}, gradient {np.max(np.abs(res.jac))}"
        )
    return {
        "mode": mode,
        "fields": list(MODES[mode]),
        "weights": res.x.tolist(),
        "scale": scale.tolist(),
        "n": len(data),
        "objective": float(res.fun),
        "gradient": float(np.abs(res.jac).max()),
    }


def decision(rule, x):
    if not len(x):
        return {"pick": None, "scores": []}
    if rule["fields"] != list(MODES[rule["mode"]]):
        raise ValueError("Wrong readout version")
    v = x[:, indices(rule["mode"])]
    z = ((v - v.mean(0)) / rule["scale"]) @ np.array(rule["weights"])
    if not np.isfinite(z).all():
        raise ValueError("Invalid score")
    return {"pick": int(np.argmax(z)), "scores": z.tolist()}
