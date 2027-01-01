"""Compare two compiled drawings using structural logits and optional command confidence."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from experiments.structure import draw_heldout_height as draw

POLICIES = ("structural", "commands", "shuffle")


def triple(values):
    return [sum(values), sum(values) / max(len(values), 1), max(values, default=0.0)]


def command_stats(groups):
    peaks = []
    entropy = []
    ambiguous = gathers = disagree = 0
    amounts = 0.0
    for logp, entries in groups:
        i = int(logp.argmax())
        types, logs, _ = entries[i]
        mode = max(range(len(entries)), key=lambda j: entries[j][2])
        disagree += int(i != mode)
        ambiguous += int(len(entries) > 1)
        peaks.append(-logp[i])
        entropy.append(-np.exp(logp) @ logp)
        gathers += sum(t >= 3 for t in types)
        amounts += sum(map(abs, logs))
    return [
        len(groups),
        ambiguous,
        *triple(peaks),
        *triple(entropy),
        gathers,
        amounts,
        disagree,
    ]


def features(s, bank, plan, menu, raw, z):
    draw.dec.check(s, bank, plan, raw, z)
    if "failure" in plan:
        if menu is not None:
            raise ValueError("Unexpected proposals")
        return []
    z = z.astype(float)
    base = s.offsets[:-1] + np.asarray(plan["picks"])
    mass = draw.pred.pool(s, z)
    norm = np.logaddexp.reduceat(z, s.offsets[:-1])
    starts = np.cumsum([0] + [max(1, len(e)) for e in bank])

    def state(plan, ids, touched):
        masks = []
        counts = []
        addresses = []
        commands = []
        for j in touched:
            k = ids[j]
            if s.panels[j]:
                masks.append(norm[j] - z[k])
                continue
            counts.append(norm[j] - mass[k])
            addresses.append(mass[k] - z[k])
            if s.classes[k]:
                a, b = starts[k : k + 2]
                if not bank[k]:
                    raise ValueError("Missing operation")
                commands.append((log_softmax(raw[a:b].astype(float)), bank[k]))
        return np.array(
            [
                len(plan["slots"]),
                len(plan["stitches"]),
                plan["regret"],
                *triple(masks),
                *triple(counts),
                *triple(addresses),
            ]
        ), np.array(command_stats(commands))

    result = []
    for rank, action in enumerate(menu["order"]["whole"][:3], 1):
        j = menu["choices"].index(action)
        v = menu["plans"][j]
        if v.get("failure"):
            continue
        draw.dec.check(s, bank, v, raw, z)
        ids = s.offsets[:-1] + np.asarray(v["picks"])
        touched = np.flatnonzero(base != ids)
        changed = np.flatnonzero(s.classes[base] != s.classes[ids])
        actual = [
            [int(i), int(s.classes[base[i]]), int(s.classes[ids[i]])] for i in changed
        ]
        if not actual or actual != action or plan["slots"] != v["slots"]:
            raise ValueError("Wrong change")
        a, b = state(plan, base, touched)
        c, d = state(v, ids, touched)
        delta = s.classes[ids] - s.classes[base]
        sizes = [
            rank,
            s.panels[touched].sum(),
            (~s.panels[touched]).sum(),
            len(changed),
            delta.sum(),
            abs(delta.sum()),
            np.abs(delta).sum(),
            len({name for i in changed for name in s.keys[i]}),
            (c[2] - a[2]) / len(touched),
        ]
        result.append(
            {
                "id": j,
                "structural": np.r_[sizes, a, c, c - a].tolist(),
                "commands": np.r_[b, d, d - b].tolist(),
            }
        )
    return result


def vector(row, k):
    return row["structural"] + ([] if k == "structural" else row["commands"])


def fit(rows, labels, k):
    x = np.array([vector(r, k) for r in rows])
    mu = x.mean(0)
    sd = x.std(0).clip(0.01)
    a = np.column_stack([np.ones(len(x)), ((x - mu) / sd).clip(-6, 6)])
    y = np.asarray(labels, dtype=int)
    if set(y) != {-1, 0, 1}:
        raise ValueError("Missing outcome")
    if k == "shuffle":
        y = np.random.default_rng(457).permutation(y)
    targets = np.eye(3)[y + 1]

    def loss(w):
        w = w.reshape(-1, 3)
        logp = log_softmax(a @ w, axis=1)
        val = -(logp * targets).sum() + 5 * np.square(w[1:]).sum()
        grad = a.T @ (np.exp(logp) - targets)
        grad[1:] += 10 * w[1:]
        return val, grad.ravel()

    opt = minimize(
        loss,
        np.zeros(3 * a.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 3000},
    )
    if not opt.success or not np.isfinite(opt.fun) or np.abs(opt.jac).max() > 0.005:
        raise ValueError(str(opt.message))
    return {
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "w": opt.x.reshape(-1, 3).tolist(),
        "steps": int(opt.nit),
        "objective": float(opt.fun),
        "residual": float(np.abs(opt.jac).max()),
    }


def decision(rows, k, model):
    values = []
    for r in rows:
        a = ((np.asarray(vector(r, k)) - model["mu"]) / model["sd"]).clip(-6, 6)
        p = softmax(np.r_[1.0, a] @ model["w"])
        values.append([r["id"], float(p[2] - p[0])])
    best = max(values, key=lambda t: t[1], default=[-1, 0])
    return {"chosen": best[0] if best[1] > 1e-8 else -1, "values": values}
