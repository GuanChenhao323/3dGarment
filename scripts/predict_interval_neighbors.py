"""Seal blind role and amount choices for the twelve frozen autonomous plans."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import train_interval_matched as matched
from audit_ordered_amounts import inventory
from compare_vertex_transfer import inputs
from decode_regional_programs import ARMS, FIT
from draw_port_stream import checked
from fit_bundle_axis import load_fit
from fit_edge_budgets import hidden
from local_choices import FROZEN
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_bundle_axis import code, predict
from predict_stitch_program import digest, read
from repeat_typed_grade import ALL
from scipy.special import softmax
from seam_fragments import signature
from torch.nn.functional import normalize
from train_interval_neighbors import Metric, checksum, protocol, slices
from train_pair_readout import backbone

SOURCES = {
    "typed_draw": "plan_typed_links",
    "typed_repeat_draw": "repeat_typed_draw",
    "regional_draw": "decode_regional_programs",
    "axis_numbers": "predict_bundle_axis",
}
METRICS = ("joint", "role", "matched")
READERS = (*METRICS, "shift", "cosine", "uniform")
POLICIES = ("original", "mode", "axis", "fixed", "median", *READERS)
EPS = 1e-12


def sweep(lo, hi, w, median):
    """Closed intervals with positive weights, one weight row per query."""
    if np.any(lo > hi) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Invalid interval or weight")
    a, b = np.argsort(lo, kind="stable"), np.argsort(hi, kind="stable")
    starts = np.unique(lo)
    left = np.searchsorted(lo[a], starts, "right") - 1
    right = np.searchsorted(hi[b], starts, "left")
    # Remove only intervals strictly to the left of a start, retaining touches.
    score = (
        w[:, a].cumsum(1)[:, left]
        - np.pad(w[:, b].cumsum(1), ((0, 0), (1, 0)))[:, right]
    )
    top = score.max(1)
    med = w[:, (lo <= median) & (median <= hi)].sum(1)
    end = hi[b][right]
    pick = np.where(score >= top[:, None] - EPS, end - starts, -1).argmax(1)
    return top, np.where(med >= top - EPS, median, (starts[pick] + end[pick]) / 2)


def infer(h, rows, query, emb, bank, opts):
    labels = rows[:, 2].astype(int)
    levels = bank["bank"][h]
    if set(labels) != set(range(len(levels))):
        raise ValueError("Incomplete role bank")
    if len(levels) == 1 and np.ptp(rows[:, 3]) == 0:
        ratio = float(rows[0, 3])
        return [{k: (0, ratio) for k in READERS} | {"values": [ratio]} for _ in query]
    idx = rows[:, 1].astype(int)
    weights = {}
    for k in READERS:
        if k == "uniform":
            weights[k] = np.full((len(query), len(idx)), 1 / len(idx))
            continue
        x, q, g = emb["joint" if k == "shift" else k]
        u = x[idx]
        v = q[(query + 250) % 500 if k == "shift" else query]
        if g is not None:
            u = normalize(u * g[h], dim=-1)
            v = normalize(v * g[h], dim=-1)
        sim = np.einsum("ik,jk->ij", v.numpy(), u.numpy(), optimize=False)
        weights[k] = softmax(sim.astype(float) * 10, axis=1)
    scores = []
    values = []
    for j, (_, logs, _) in enumerate(levels):
        select = labels == j
        intervals = rows[select, 4:]
        median = next(
            (math.exp(logs[t]) for t, (_, _, l, r) in enumerate(opts[h, j]) if l < r),
            1.0,
        )
        score, amt = sweep(
            *intervals.T, np.vstack([w[:, select] for w in weights.values()]), median
        )
        scores.append(score)
        values.append(amt)
    scores = np.stack(scores, 1)
    amounts = np.stack(values, 1)
    pick = (scores >= scores.max(1, keepdims=True) - EPS).argmax(1)
    result = [{"values": v.tolist()} for v in amounts[: len(query)]]
    for row, j in enumerate(pick):
        result[row % len(query)][READERS[row // len(query)]] = (
            int(j),
            float(amounts[row, j]),
        )
    return result


def load_models(root, data, cfg, x, q, m):
    folder = root / "interval_metric"
    p = folder / "records.npy"
    fit = folder / "all/done.json"
    t = np.load(p, allow_pickle=False)
    status = read(fit)
    control = root / "interval_matched/all/done.json"
    c = read(control)
    if (
        read(folder / "protocol.json")
        != {**protocol(root, data, cfg), "records": digest(p)}
        or status["source"] != digest(folder / "protocol.json")
        or status["target"] != checksum(t)
        or status["n"] != 10000
        or c["source"] != digest(fit)
        or c["code"] != digest(Path(matched.__file__))
        or c["plan"] != digest(matched.SPEC)
        or [v[0] for v in c["history"]]
        != [v[0] for v in status["fits"]["joint"]["history"]]
    ):
        raise ValueError("Different training")
    emb = {"cosine": (normalize(x, dim=-1), normalize(q, dim=-1), None)}
    for k in METRICS:
        path = (control if k == "matched" else fit).with_name(k + ".pt")
        info = c if k == "matched" else status["fits"][k]
        if digest(path) != info["weights"] or len(info["history"]) != 18:
            raise ValueError("Changed model")
        net = Metric(x.size(1), len(m["bank"]))
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval()
        emb[k] = (net.encoder(x), net.encoder(q), net.gates.exp())
    return t, emb, [digest(fit), digest(control)]


def plans(a, b, d):
    out = {
        k + "_" + s: (a["plans"] if s == ALL[0] else b["plans"][s])[k]
        for s in ALL
        for k in ARMS
    }
    out.update({"regional_" + k: d["plans"][k] for k in ARMS})
    return out


def assemble(plan, slots, axis, chosen, options, m):
    out = {"original": plan["operations"], "mode": plan["mode"], "axis": axis}
    out.update({k: [] for k in (*READERS, "median", "fixed")})
    for h, j, t in slots:
        z = chosen[h]
        for k in (*READERS, "median", "fixed"):
            a, r = (
                (j, z["values"][j])
                if k == "fixed"
                else z["joint" if k == "median" else k]
            )
            kind, op, lo, hi = options[h, a][t]
            if lo == hi or k == "median" or r == math.exp(m["bank"][h][a][1][t]):
                out[k].append(op)
            else:
                if not lo - 1e-10 <= r <= hi + 1e-10:
                    raise ValueError("Outside range")
                out[k].append(code(kind, math.log(r)))
    return out


@torch.no_grad()
def run(features, data, serial, plain, root, first, published):
    private(root)
    _, _, _, q, cfg, ctx = hidden(features, data, serial, plain, root, "val")
    _, x, train = backbone(features, data, serial, plain, "train")
    path = root / "typed_fit/all/done.json"
    m = read(path)
    t, emb, fits = load_models(root, data, train, x, q, m)
    files = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    origins = {k: digest(root / k / "all/done.json") for k in SOURCES}
    if (
        tuple(origins.values())[:2] != FROZEN
        or files["regional_draw"][0]["fit"] != FIT
        or files["typed_draw"][0]["fit"] != digest(path)
        or cfg["paired"] != train["paired"]
        or any(a["paired"] != cfg["paired"] for a, _ in files.values())
    ):
        raise ValueError("Changed plans")
    weights = load_fit(root, data, cfg)
    options = inventory(m, weights)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *SOURCES.values(),
                "train_interval_neighbors",
                "train_interval_matched",
                "fit_bundle_axis",
                "fit_edge_budgets",
                "train_pair_readout",
                "audit_ordered_amounts",
                "marginal_draw",
                "read_bundle_roles",
            )
        ),
        "origin": origins,
        "fits": fits,
        "paired": cfg["paired"],
    }
    rows = []
    needed = defaultdict(set)
    pending = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in files.items()}
        a, b, d, ax = [checked(root / k, f, i) for k, (_, f) in files.items()]
        if (
            b["input"] != sig["typed_draw"]
            or d["input"] != b["input"]
            or any(ax["input"][k] != sig[k] for k in ax["input"])
        ):
            raise ValueError("Unpaired")
        pending[i] = {}
        for k, v in plans(a, b, d).items():
            v = {**v, "operations": v["mode"] if "marginal" in k else v["operations"]}
            z = predict(v, m, weights, ctx[i - 1], ctx[i % 500])
            if k.startswith("typed_") and z != ax["runs"][k.split("_")[1]]:
                raise ValueError("Axis drift")
            for h, _, _ in z["slots"]:
                needed[h].add(i - 1)
            pending[i][k] = (
                {"operations": v["operations"], "mode": v["mode"]},
                z["slots"],
                z["codes"]["axis"],
            )
        rows.append({"rank": i, "input": sig})
    chosen = defaultdict(dict)
    for h, obs in slices(t):
        if h not in needed:
            continue
        ids = np.array(sorted(needed[h]))
        for a in range(0, len(ids), 32):
            sub = ids[a : a + 32]
            for rank, z in zip(sub, infer(h, obs, sub, emb, m, options), strict=True):
                chosen[rank + 1][h] = z
    for row in rows:
        i = row["rank"]
        row["runs"] = {
            k: assemble(*v, chosen[i], options, m) for k, v in pending.pop(i).items()
        }
    out = root / "interval_predictions"
    part = "first" if first else "all"
    if not published:
        seal(out, meta, rows, first)
    old, idx = inputs(out, part, Path(__file__).stem)
    if old != meta or any(
        checked(out, idx, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different predictions")
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
