"""Fit a variable-list selector from balanced edits of shadow planner errors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from direct_gather_mode import finish
from draw_port_stream import checked
from fit_shadow_planner import inputs as source
from learn_list_choice import prepare
from predict_stitch_program import digest, read, record_json
from scipy.optimize import minimize
from score_anonymous_beam import shape
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure
from torch.nn.functional import normalize

from experiments.structure import visual_residual as visual
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

STUDY = "residual_learning"
SPEC = Path("docs/learning-edit-choice.md")
ARMS = ("fullscore", "planner", "shuffle")
COLUMNS = (
    "keep",
    "pieces",
    "groups",
    "classes",
    "fine",
    "mean",
    "broad",
    "panels",
    "stitches",
    "panel_deviation",
    "stitch_deviation",
    "probability",
    "raw",
    "white",
    "raw_norm",
    "white_norm",
    "votes",
)
TRAIN = "d6184ad606e85c2c842f5e8203205a55546603f14e606875b9bfb97954789da0"


def describe(dec, plan, donors, spaces, j, menu):
    changes, a, b, scores, cost, _, (fine, broad) = menu
    base = dec.offsets[:-1] + plan["picks"]
    p = np.exp(-fine)
    p /= np.add.reduceat(p, dec.offsets[:-1])[dec.groups]
    codes = dec.codes
    votes = np.log(
        np.bincount(codes[donors].ravel(), minlength=int(codes.max() + 1)) + 0.5
    )
    panel = dec.classes * dec.is_panel
    stitch = dec.classes * ~dec.is_panel
    attrs = np.stack((broad, panel, stitch, p, votes[codes]), axis=1)
    values = attrs[base].sum(0)
    steps = np.zeros((len(changes), 7))
    D = [np.zeros((len(changes), len(w[0]))) for w, _ in spaces]
    for i, c in enumerate(changes[1:], 1):
        g, h = np.array(c).T
        old = base[g]
        steps[i, :2] = (len(g), (codes[old] != codes[h]).sum())
        steps[i, 2:] = (attrs[h] - attrs[old]).sum(0)
        for d, (W, _) in zip(D, spaces, strict=True):
            d[i] = (W[codes[h]] - W[codes[old]]).sum(0)
    groups, coarse, reg, pc, sc, prob, support = (steps[a] + steps[b]).T
    pc += values[1]
    sc += values[2]
    lengths = []
    for k, (W, x), d in zip(("raw", "white"), spaces, D, strict=True):
        proj = d @ (x[j] - W[codes[base]].sum(0))
        norm = 2 * (scores[k] + proj[a] + proj[b])
        if norm.min() < -1e-5:
            raise ValueError("Negative squared norm")
        lengths.append(norm.clip(min=0))
    features = np.column_stack(
        [
            b == 0,
            (a > 0).astype(int) + (b > 0),
            groups,
            coarse,
            cost,
            cost / np.maximum(1, groups),
            reg,
            pc,
            sc,
            abs(pc - panel @ p),
            abs(sc - stitch @ p),
            prob,
            scores["raw"],
            scores["white"],
            *lengths,
            support,
        ]
    )
    if not np.isfinite(features).all() or features.shape != (len(a), len(COLUMNS)):
        raise ValueError("Bad features")
    return features


def grade(dec, plan, menu, f, target):
    changes, a, b, _, _, _, weights = menu
    base = dec.offsets[:-1] + plan["picks"]
    ok = np.flatnonzero((f[:, 7] == len(target[0])) & (f[:, 8] == len(target[1])))
    y = np.zeros(len(f))
    for t in ok:
        ids = visual.edit(base, changes, a[t], b[t])
        p = dec.unpack(ids, *weights)
        result = compare(shape(p["actions"]), target)
        if not result["both"]:
            raise ValueError("Wrong totals")
        y[t] = result["incidence"]
    if y[0] != compare(shape(plan["actions"]), target)["incidence"]:
        raise ValueError("Original drift")
    return y


def objective(x, y, ptr):
    start = ptr[:-1]
    groups = np.repeat(np.arange(len(start)), np.diff(ptr))
    target = y / np.add.reduceat(y, start)[groups]

    def fg(w):
        z = x @ w
        z -= np.maximum.reduceat(z, start)[groups]
        e = np.exp(z)
        denom = np.add.reduceat(e, start)
        return np.log(denom).sum() - target @ z + 0.5 * (w @ w), x.T @ (
            e / denom[groups] - target
        ) + w

    return fg


def fit(examples, arm):
    rng = np.random.default_rng(1212)
    design = []
    labels = []
    for x, y in examples:
        if not 0 < y.sum() < len(y):
            continue
        if arm == "planner":
            x = x[:, :12]
        design.append(x - x.mean(0))
        labels.append(rng.permutation(y) if arm == "shuffle" else y)
    ptr = np.cumsum([0] + list(map(len, labels)))
    x = np.vstack(design)
    scale = np.maximum(np.sqrt((x * x).mean(0)), 0.001)
    x /= scale
    sol = minimize(
        objective(x, np.concatenate(labels), ptr),
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 2000, "maxcor": 40},
    )
    if not sol.success or np.abs(sol.jac).max() > 1e-3:
        raise ValueError(str(sol.message))
    return {
        "weights": (sol.x / scale).tolist(),
        "loss": float(sol.fun),
        "lists": len(labels),
    }


def select(x, arm):
    w = np.array(arm["weights"])
    z = x[:, : len(w)] @ w
    if not np.isfinite(z).all():
        raise ValueError("Invalid score")
    return int(z.argmax())


@torch.no_grad()
def run(features, data, serial, plain, root, paired, first, verify):
    m, meta, _folder, lists, files, dec, z, path = prepare(
        features, data, serial, root, paired, False
    )
    x, cfg, _, _ = source(features, data, serial, paired, root, False)
    n = m["n"]
    if n != 8000 or len(z) != 2000 or meta["lists"] != TRAIN:
        raise ValueError("Wrong split")
    keys, vocab, y, _ = visual.fit.train_rows(data, paired, cfg, n)
    if keys != dec.keys or vocab != dec.vocab:
        raise ValueError("Menu mismatch")
    y = y.numpy()
    W, b, L = visual.regression(dec.codes[y], x[:n].numpy(), int(dec.codes.max() + 1))
    q = x[n:].numpy() - b
    spaces = ((W, q), (visual.whiten(W, L), visual.whiten(q, L)))
    sim = (normalize(x[n:], dim=1) @ normalize(x[:n], dim=1).T).numpy()
    order = np.argsort(-sim, kind="stable", axis=1)[:, :64]
    ports = visual.footprint(dec)
    stamp = {
        "meta": meta,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "planner": digest(Path(visual.__file__)),
        "fit": digest(Path(visual.fit.__file__)),
        "map": visual.fit.checksum(W),
        "columns": list(COLUMNS),
        "helpers": signature(
            (
                "draw_port_components",
                "learn_list_choice",
                "fit_shadow_planner",
                "score_prefix_beam",
                "audit_sewn_order",
            )
        ),
    }
    d = root / STUDY / "train"
    part = "first" if first else "all"
    if first:
        d.mkdir(exist_ok=True, parents=True)
        record_json(d / "protocol.json", stamp)
    else:
        visual.earlier.base.check(d, "first")
        if read(d / "protocol.json") != stamp:
            raise ValueError("Changed pilot")
    if verify:
        visual.earlier.base.check(d, part)
    examples = []
    saved = {}
    k = 16 if first else 2000
    for rank, r in enumerate(records(path), 1):
        if rank <= n:
            continue
        if rank > n + k:
            break
        i = rank - n
        row = checked(lists, files, i)
        if row["train_rank"] != rank or r["split"] != "train":
            raise ValueError("Order changed")
        v = row["candidates"][0]
        donors = y[order[i - 1]]
        menu = visual.menu(v, dec, ports, donors, z[i - 1], spaces, i - 1)
        orig = dec.unpack(dec.offsets[:-1] + v["picks"], *menu[-1])
        if orig["actions"] != v["actions"] or abs(orig["fine"] - v["fine"]) > 1e-5:
            raise ValueError("Base changed")
        f = describe(dec, v, donors, spaces, i - 1, menu)
        label = grade(dec, v, menu, f, structure(json.loads(target_of(r))))
        arr = np.column_stack([f, label])
        dest = d / f"case_{i:04d}.npy"
        if verify or dest.exists():
            if not np.array_equal(np.load(dest, allow_pickle=False), arr):
                raise ValueError("Training drift")
        else:
            with dest.open("xb") as h:
                np.save(h, arr, allow_pickle=False)
        saved[dest.name] = digest(dest)
        examples.append((f, label))
        if i % 200 == 0:
            print(i, flush=True)
    if len(examples) != k:
        raise ValueError("Missing training rows")
    info = {
        "n": k,
        "proposals": sum(len(t) for _, t in examples),
        "mixed": sum(int(0 < t.sum() < len(t)) for _, t in examples),
        "original": sum(int(t[0]) for _, t in examples),
        "available": sum(int(t.any()) for _, t in examples),
    }
    print(info, flush=True)
    if not first:
        rules = {a: fit(examples, a) for a in ARMS}
        if any(v["lists"] != info["mixed"] for v in rules.values()):
            raise ValueError("Missing mixed examples")
        result = json.loads(
            compact(
                {"info": info, "rules": rules, "source": digest(d / "protocol.json")}
            )
        )
        record_json(d / "fit.json", result)
        saved["fit.json"] = digest(d / "fit.json")
    if not verify:
        finish(d, part, saved)
    print(part, digest(d / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    for k in ("first", "verify"):
        group.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
