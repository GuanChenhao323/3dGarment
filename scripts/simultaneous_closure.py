"""Close panel loops and linearized directed arc-length relations in one solve."""

from copy import deepcopy

import numpy as np

from sewable.core.geometry import GL_T, GL_W


def curves(items):
    kinds = []
    controls = np.zeros((len(items), 4))
    for i, e in enumerate(items):
        kinds.append(e[0])
        if e[0] == "quad":
            controls[i, :2] = e[1]
        elif e[0] == "cubic":
            controls[i] = [*e[1], *e[2]]
        elif e[0] == "arc":
            controls[i, 0] = e[1]
        elif e != ["line"]:
            raise ValueError("Unexpected generated curve")
    return np.array(kinds), controls


def measure(d, spec):
    """Arc length and derivative with respect to the chord, SGSL controls fixed."""
    kinds, c = spec
    size = np.linalg.norm(d, axis=1)
    grad = d / np.maximum(size[:, None], 1e-12)
    at = (kinds == "arc") & (np.abs(c[:, 0]) >= 1e-6)
    h = size[at] / 2
    s = np.abs(c[at, 0])
    theta = np.arctan2(s, h)
    size[at] = 2 * (s * s + h * h) / s * theta
    grad[at] *= (2 * h / s * theta - 1)[:, None]
    t = GL_T[None, :, None]
    for k in ("quad", "cubic"):
        at = kinds == k
        if not at.any():
            continue
        u = c[at, None, :2]
        chord = d[at, None, :]
        if k == "quad":
            deriv = chord + 2 * (1 - 2 * t) * u
            coeff = 1.0
        else:
            v = c[at, None, 2:]
            coeff = 6 * t * (1 - t)
            deriv = 3 * ((1 - t) ** 2 * u - t * t * v) + coeff * (chord + v - u)
        speed = np.linalg.norm(deriv, axis=2)
        size[at] = speed @ GL_W
        grad[at] = np.sum(
            GL_W[None, :, None] * coeff * deriv / np.maximum(speed[:, :, None], 1e-12),
            axis=1,
        )
    return size, grad


def incidence(counts):
    p = np.repeat(np.arange(len(counts)), counts)
    h = np.zeros((2 * len(counts), 2 * len(p)))
    for i in (0, 1):
        h[2 * p + i, 2 * np.arange(len(p)) + i] = 1
    return h


def equations(d, edges, factors, spec):
    size, deriv = measure(d, spec)
    f = (size[edges] * factors).sum(axis=1)
    j = np.zeros((len(edges), d.size))
    for k in (0, 1):
        j[np.arange(len(edges))[:, None], 2 * edges + k] = deriv[edges, k] * factors
    return f, j


def close(d, counts, edges, factors, spec):
    if (
        sum(counts) != len(d)
        or len(set(edges.flatten())) != edges.size
        or not np.isfinite(d).all()
        or min(counts) < 3
    ):
        raise ValueError("Inconsistent plan")
    h = incidence(counts)
    w = np.repeat(np.maximum(np.linalg.norm(d, axis=1), 1.0), 2)
    hw = h * w
    right = hw.T / np.sum(hw, axis=1)
    projected = np.diag(w) - right @ hw
    initial = d.flatten()
    independent = initial - right @ (h @ initial)
    x = independent.copy()
    accepted = 0
    stalled = False
    # First linearization is at the unclosed vectors. Thereafter steps stay
    # in the null space of the panel equations, including under backtracking.
    for it in range(8):
        at = initial if it == 0 else x
        f, j = equations(at.reshape(-1, 2), edges, factors, spec)
        f += j @ (x - at)
        b = projected @ j.T
        gram = j @ b
        ridge = max(1.0, float(gram.diagonal().max(initial=0))) * 1e-9
        delta = -b @ np.linalg.solve(gram + np.eye(len(f)) * ridge, f)
        prev = equations(x.reshape(-1, 2), edges, factors, spec)[0]
        if np.max(np.abs(prev), initial=0) < 1e-4:
            break
        for power in range(7):
            trial = x + delta * (0.5**power)
            v = trial.reshape(-1, 2)
            if not np.isfinite(v).all() or np.min(np.linalg.norm(v, axis=1)) < 0.1:
                continue
            r = equations(v, edges, factors, spec)[0]
            if r @ r < prev @ prev:
                x = trial
                accepted += 1
                break
        else:
            if it == 0:
                continue
            stalled = True
            break
    gap = float(np.max(np.abs(h @ x)))
    if gap > 1e-5:
        raise ValueError("Lost loop consistency")
    return x.reshape(-1, 2), {
        "updates": accepted,
        "stalled": int(stalled),
        "gap_mm": gap,
    }


def decode(draft, rules):
    geom = deepcopy(draft["drawing"]["geometry"])
    panels = geom["panels"]
    counts = [len(p["edges"]) for p in panels]
    names = [(p["name"], j) for p in panels for j in range(len(p["edges"]))]
    index = {key: i for i, key in enumerate(names)}
    spec = curves([e for p in panels for e in p["edges"]])
    edges = np.array(
        [[index[tuple(a)], index[tuple(b)]] for a, b, _ in geom["stitches"]], int
    ).reshape(-1, 2)
    factors = np.tile([1.0, -1.0], (len(edges), 1))
    if len(edges) != len(rules):
        raise ValueError("Unexpected instructions")
    for i, rule in enumerate(rules):
        if rule:
            kind, side, ratio = rule
            if kind != "gather" or side not in (0, 1) or not 1.1 <= ratio <= 3.00001:
                raise ValueError("Unknown rule")
            factors[i, side] /= ratio
    d = np.asarray(draft["vectors"], float)
    v, stats = close(d, counts, edges, factors, spec)
    pos = 0
    shifts = []
    for n, p in zip(counts, panels, strict=True):
        prev = np.asarray(p["verts"])
        u = v[pos : pos + n]
        loc = np.cumsum(u, axis=0) - u
        loc += prev.mean(axis=0) - loc.mean(axis=0)
        shifts.extend(np.abs(loc - prev).sum(axis=1))
        p["verts"] = loc.tolist()
        pos += n
    stats["from_free_um"] = round(1000 * max(shifts))
    stats["chord_rms_um"] = round(1000 * np.sqrt(np.mean(np.sum((v - d) ** 2, axis=1))))
    return geom, stats
