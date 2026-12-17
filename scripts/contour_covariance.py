"""Fit generated contours to predicted joins under a covariance learned per slot and mask."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import curve_params
from audit_boundary_bundles import restore
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from draw_slot_contours import library
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from scipy.linalg import block_diag
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from train_reachable_vertex import lengths

from sewable.gen.stitch_program import compact

SOURCE = "596de98cf8bb8c85801eefacaffb2acc2915738a46c0a62e1089c95f3c0c90e8"
FILES = {
    "draw": "draw_conditional_links",
    "plans": "plan_conditional_links",
    "typed_construction": "draw_typed_construction",
}
ARMS = ("no_ease", "isotropic", "diagonal", "prior", "equal", "full")
PLAN = Path("docs/contour-covariance.md")


def fit(points):
    y = np.asarray(points, float)
    if y.ndim != 3 or y.shape[2] != 2 or len(y) == 0 or not np.isfinite(y).all():
        raise ValueError("Bad training panels")
    y = (y - y.mean(1, keepdims=True)).reshape(len(y), -1)
    m = y.mean(0)
    cov = (y - m).T @ (y - m) / len(y)
    eye = np.eye(len(m))
    gains = {}
    for k, c in (("full", cov), ("diagonal", np.diag(np.diag(cov)))):
        g = eye - 100 * np.linalg.inv(c + 109 * eye)
        gains[k] = (g + g.T) * 0.5
    return m, gains, len(y)


def stats(file):
    buckets = library(file, 10000)
    return {k: fit([v[:, :2] for _, _, v in rows]) for k, rows in buckets.items()}


def prior(y, model, mode):
    m, gains, _ = model
    n = len(y)
    if m.shape != (2 * n,):
        raise ValueError("Mismatch with mask")
    u = np.tile(np.eye(2), (n, 1))
    g = np.eye(2 * n) if mode == "isotropic" else gains[mode]
    y0 = y - y.mean(0)
    x = (m + g @ (y0.ravel() - m)).reshape(n, 2)
    a = y + (x - x.mean(0)) - y0
    h = 100 * g
    # Condition the correction on a zero sum along each coordinate.
    b = h @ u
    projected = h - b @ np.linalg.solve(u.T @ b, b.T)
    return a.ravel(), (projected + projected.T) * 0.5, np.linalg.inv(h)


def system(obj, rules):
    starts = {}
    verts = []
    ends = []
    edges = []
    for p in obj["panels"]:
        first = len(verts)
        n = len(p["verts"])
        if n != len(p["edges"]):
            raise ValueError("Wrong ring")
        for j, e in enumerate(p["edges"]):
            starts[p["name"], j] = first + j
            ends.append(first + (j + 1) % n)
            edges.append(curve_params(e))
        verts.extend(p["verts"])
    ij = []
    scale = []
    for (a, b, _), r in zip(obj["stitches"], rules, strict=True):
        ia, ib = starts[tuple(a)], starts[tuple(b)]
        ratio = 1.0
        if r and r[0] == "gather":
            if r[1] not in (0, 1) or r[2] < 1.1:
                raise ValueError("Invalid gather")
            ratio = r[2]
            if r[1]:
                ia, ib = ib, ia
        elif r and r[0] != "ease":
            raise ValueError("Unknown type")
        ij.extend((ia, ib))
        scale.append([1.0, -ratio])
    if len(ij) != len(set(ij)) or not ij:
        raise ValueError("Bad stitches")
    kind, c = zip(*(edges[i] for i in ij), strict=True)
    return (
        np.array(ij),
        np.array(ends)[ij],
        torch.tensor(kind),
        torch.tensor(c, dtype=torch.float64),
        np.array(scale),
    )


def residual(x, sys, equal=False, derivative=False):
    i, j, k, c, scale = sys
    v = x.reshape(-1, 2)
    d = torch.from_numpy(v[j] - v[i]).requires_grad_(derivative)
    if equal:
        scale = np.broadcast_to([1.0, -1.0], scale.shape)
    w = scale / np.linalg.norm(scale, axis=1, keepdims=True)
    l = lengths(d, k, c)
    value = (w * l.detach().numpy().reshape(-1, 2)).sum(1)
    if not derivative:
        return value
    grad = torch.autograd.grad(l.sum(), d)[0].numpy() * w.reshape(-1, 1)
    jac = np.zeros((len(w), len(x)))
    # Self-seams can share a vertex within one row.
    rows = np.arange(len(i)) // 2
    for axis in (0, 1):
        np.add.at(jac, (rows, 2 * i + axis), -grad[:, axis])
        np.add.at(jac, (rows, 2 * j + axis), grad[:, axis])
    return value, jac


def solve(a, h, precision, sys, equal=False):
    def cost(x):
        d = x - a
        r = residual(x, sys, equal)
        return float(d @ precision @ d + r @ r / 9)

    x = a.copy()
    history = [cost(x)]
    for _ in range(4):
        r, j = residual(x, sys, equal, True)
        b = h @ j.T
        proposal = a + b @ np.linalg.solve(j @ b + 9 * np.eye(len(r)), j @ (x - a) - r)
        candidates = [x + t * (proposal - x) for t in (1.0, 0.5, 0.25)]
        values = list(map(cost, candidates))
        if not np.isfinite([*values, *history]).all():
            raise ArithmeticError("Divergent iteration")
        best = int(np.argmin(values))
        if values[best] >= history[-1]:
            break
        x = candidates[best]
        history.append(values[best])
    return x, history


def draw(obj, x):
    xy = x.reshape(-1, 2)
    panels = []
    j = 0
    for p in obj["panels"]:
        v = np.asarray(p["verts"])
        q = xy[j : j + len(v)]
        if not np.allclose(q.mean(0), v.mean(0), atol=1e-6, rtol=0):
            raise ValueError("Center drift")
        panels.append({**p, "verts": q.tolist()})
        j += len(v)
    if j != len(xy):
        raise ValueError("Incomplete ring")
    out = {**obj, "panels": panels}
    try:
        parse_output(compact(out), "geometry")
    except ERRORS as exc:
        return {"status": "generation_rejected", "reason": str(exc), "geometry": out}
    return {"status": "ok", "geometry": out}


def generate(bank, fitmeta, b, p, c):
    free = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]
    if free["status"] != "ok":
        raise ValueError("Missing Free")
    obj = free["geometry"]
    base = c["entries"][c["owners"]["no_ease"]]
    plan = p["plans"]["joint"]
    slots, _ = restore(fitmeta, plan, False)
    keys = [(a[0], t) for a, t in sorted(slots.items())]
    parts = [
        (np.asarray(panel["verts"], float), bank[key])
        for panel, key in zip(obj["panels"], keys, strict=True)
    ]
    if base["drawing"]["geometry"]["stitches"] != obj["stitches"]:
        raise ValueError("Different baseline")
    sys = system(obj, base["rules"])
    draws = {"no_ease": base["drawing"]}
    costs = {}
    for mode in ("isotropic", "diagonal", "full"):
        arrays = [prior(y, v, mode) for y, v in parts]
        aa, hh, pp = zip(*arrays, strict=True)
        a, h, precision = np.concatenate(aa), block_diag(*hh), block_diag(*pp)
        if mode == "full":
            draws["prior"] = draw(obj, a)
        for key in ("equal", "full") if mode == "full" else (mode,):
            try:
                x, costs[key] = solve(a, h, precision, sys, key == "equal")
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                draws[key] = {"status": "generation_rejected", "reason": str(exc)}
                continue
            draws[key] = draw(obj, x)
    return {
        "support": [v[2] for y, v in parts],
        "drawings": draws,
        "costs": costs,
        "rules": base["rules"],
    }


def run(paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", u) for k, u in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in FILES}
    m = src["typed_construction"][0]
    fitfile = root.parent / "fit/all/done.json"
    file = paired / "geometry.train.jsonl"
    if not (
        h["typed_construction"] == SOURCE
        and all(m["sources"][k] == h[k] for k in ("plans", "draw"))
        and m["paired"] == digest(paired / "paired.json")
        and digest(file) == read(paired / "paired.json")["train"]["geometry"]["sha256"]
        and digest(fitfile) == src["plans"][0]["fit"]
    ):
        raise ValueError("Wrong archive")
    fitmeta = read(fitfile)
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "draw_slot_contours",
                    "train_reachable_vertex",
                    "anonymous_pattern",
                    "audit_boundary_bundles",
                    "boundary_bundles",
                    "marginal_draw",
                    "score_stitch_program",
                )
            ),
        },
        "fit": digest(fitfile),
        "paired": m["paired"],
        "plan": digest(PLAN),
    }
    if first:
        library(file, 128)
    bank = stats(file)
    print("trained", len(bank), sum(v[2] for v in bank.values()), flush=True)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        b, p, c = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if b["input"] != sig["plans"] or any(
            c["input"][k] != sig[k] for k in ("draw", "plans")
        ):
            raise ValueError("Wrong generated plan")
        rows.append({"rank": i, "input": sig, **generate(bank, fitmeta, b, p, c)})
        if i % 50 == 0:
            print("constructed", i, flush=True)
    seal(root / "contour_covariance", meta, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
