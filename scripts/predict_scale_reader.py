"""Select numerical scales on frozen image-generated operations without references."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from audit_dictionary_scale import quantize
from audit_ordered_amounts import inventory
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_bundle_axis import load_fit
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_bundle_axis import code
from predict_interval_neighbors import ALL, EPS, load_models, sweep
from predict_stitch_program import digest, read
from scipy.special import softmax
from seam_fragments import signature
from torch.nn.functional import normalize
from train_interval_neighbors import slices
from train_pair_readout import backbone

PLAN = Path("docs/scale-reader.md")
PARENT = "2f823afd651fb221878e66f68291b46aec6b2878fa527d5c0725227ccd9581cb"
ARMS = ("original", "fixed", "bits3", "bits5", "uniform", "shift", "round")
ORIGIN = {
    "axis_numbers": "predict_bundle_axis",
    "interval_predictions": "predict_interval_neighbors",
}


def grid_choice(lo, hi, weights, values):
    """Columns index training observations. Ties prefer the first code."""
    if np.any(lo > hi) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Invalid support")
    hit = (lo[:, None] <= values) & (values <= hi[:, None])
    scores = weights @ hit.astype(float)
    return (scores >= scores.max(1, keepdims=True) - EPS).argmax(1)


def menu(triple):
    a, b, c = triple
    if not a <= b <= c or not a < c:
        raise ValueError("Expected a changing scale")
    return np.array([b, *quantize(a, c, 7), *quantize(a, c, 24)])


def predict_group(h, obs, needs, emb, model, params):
    x, q, g = emb
    train = x[obs[:, 1].astype(int)]
    u = normalize(train * g[h], dim=-1).numpy()
    for j, ids in sorted(needs.items()):
        types, med, _ = model["bank"][h][j]
        if not any(types):
            continue
        a, c = params[f"{h}_{j}"][-5:-3]
        varying = {
            (float(l), float(b), float(r))
            for l, b, r in zip(a, med, c, strict=True)
            if l < r
        }
        if not varying:
            continue
        (triple,) = varying
        logs = menu(triple)
        values = np.array([math.exp(v) for v in logs])
        keep = obs[:, 2] == j
        lo, hi = obs[keep, 4:].T
        ranks = np.array(sorted(ids))
        for start in range(0, len(ranks), 32):
            sub = ranks[start : start + 32]
            idx = sub - 1
            v = normalize(q[np.r_[idx, (idx + 250) % 500]] * g[h], dim=-1).numpy()
            sim = np.einsum("ik,jk->ij", v, u, optimize=False)
            w = softmax(sim.astype(float) * 10, axis=1)[:, keep]
            own = w[: len(idx)]
            _, opt = sweep(lo, hi, own, values[0])
            three = grid_choice(lo, hi, own, values[:8])
            five = grid_choice(
                lo, hi, np.vstack((w, np.full(len(lo), 1 / len(obs)))), values
            )
            nearest = np.abs(np.log(opt[:, None]) - logs).argmin(1)
            for b, i in enumerate(sub):
                picks = [three[b], five[b], five[-1], five[len(idx) + b], nearest[b]]
                scale = math.log(opt[b]) if opt[b] != values[0] else logs[0]
                yield (
                    int(i),
                    j,
                    (
                        [int(p) for p in picks],
                        [float(scale), *[float(logs[p]) for p in picks]],
                    ),
                )


def assemble(slots, chosen, opts):
    out = {k: [] for k in ARMS}
    for h, j, t in slots:
        typ, orig, lo, hi = opts[h, j][t]
        out["original"].append(orig)
        if lo == hi:
            for k in ARMS[1:]:
                out[k].append(orig)
        else:
            for k, v in zip(ARMS[1:], chosen[h, j][1], strict=True):
                if not lo - 1e-10 <= math.exp(v) <= hi + 1e-10:
                    raise ValueError("Scale outside training support")
                out[k].append(code(typ, v))
    return out


@torch.no_grad()
def run(features, data, serial, plain, root, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, q, val = backbone(features, data, serial, plain, "val")
    m = read(root / "typed_fit/all/done.json")
    params = load_fit(root, data, cfg)
    opts = inventory(m, params)
    t, emb, fits = load_models(root, data, cfg, x, q, m)
    files = {k: inputs(root / k, "all", s) for k, s in ORIGIN.items()}
    old = files["interval_predictions"][0]
    origin = {k: digest(root / k / "all/done.json") for k in files}
    if (
        origin["interval_predictions"] != PARENT
        or old["origin"]["axis_numbers"] != origin["axis_numbers"]
        or old["fits"] != fits
        or not cfg["paired"] == val["paired"] == old["paired"]
    ):
        raise ValueError("Changed frozen reader")
    record = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "helpers": signature(
            (
                *ORIGIN.values(),
                "audit_dictionary_scale",
                "fit_bundle_axis",
                "audit_ordered_amounts",
                "marginal_draw",
                "train_pair_readout",
                "train_interval_neighbors",
            )
        ),
        "inputs": origin,
        "paired": cfg["paired"],
    }
    needs = defaultdict(lambda: defaultdict(set))
    rows = []
    pending = {}
    for i in PILOT if first else range(1, 501):
        ids = {k: f[f"case_{i:03d}.json"] for k, (_, f) in files.items()}
        ax, pred = [checked(root / k, f, i) for k, (_, f) in files.items()]
        if pred["input"]["axis_numbers"] != ids["axis_numbers"]:
            raise ValueError("Unpaired plans")
        for seed in ALL:
            for h, j, _ in ax["runs"][seed]["slots"]:
                needs[h][j].add(i)
        pending[i] = (ax, pred)
        rows.append({"rank": i, "input": ids})
    chosen = defaultdict(dict)
    for h, obs in slices(t):
        if h in needs:
            for i, j, z in predict_group(h, obs, needs[h], emb["joint"], m, params):
                chosen[i][h, j] = z
    for row in rows:
        i = row["rank"]
        ax, pred = pending.pop(i)
        row["choices"] = {f"{h}_{j}": z[0] for (h, j), z in chosen[i].items()}
        row["runs"] = {}
        for seed in ALL:
            name = "typed_" + seed
            ops = assemble(ax["runs"][seed]["slots"], chosen[i], opts)
            if any(ops[k] != pred["runs"][name][k] for k in ("original", "fixed")):
                raise ValueError(f"Different archived scale at {i}, {seed}")
            row["runs"][name] = ops
    out = root / "scale_prediction"
    part = "first" if first else "all"
    if not published:
        seal(out, record, rows, first)
    saved, idx = inputs(out, part, Path(__file__).stem)
    if saved != record or any(
        checked(out, idx, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different prediction")
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
