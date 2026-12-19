"""Blind whole-plan selection with a centered ridge readout of the archived inputs."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from local_choices import FROZEN
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from repeat_typed_grade import ALL
from scipy.linalg import solve
from seam_fragments import signature
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact

SPEC = Path("docs/graph-ridge.md")
ORDER = tuple((s, k) for s in ALL for k in ("typed", "marginal", "shuffled"))
METHODS = ("first", "plurality", "prior", "rotated", "ridge")


def grouping(keys, vocab):
    mapping = []
    states = []
    for k, v in zip(keys, vocab, strict=True):
        if v[0] or any(not opt for opt in v[1:]):
            raise ValueError("Missing absence category")
        cats = [(sum(t) if len(k) == 1 else len(t)) for t in v[1:]]
        lut = {}
        for t in [None, *cats]:
            if t not in lut:
                lut[t] = len(states)
                states.append([list(k), t])
            mapping.append(lut[t])
    return np.asarray(mapping), states


def fit(x, targets):
    x = np.asarray(x, dtype=np.float64)
    center = x.mean(0)
    avg = targets.mean(0)
    a = x - center
    gram = a.T @ a
    penalty = float(gram.trace() / len(gram))
    if penalty <= 0:
        raise ValueError("No training variation")
    gram.flat[:: len(gram) + 1] += penalty
    rhs = a.T @ (targets - avg)
    w = solve(gram, rhs, assume_a="pos")
    if not np.allclose(gram @ w, rhs, atol=1e-7, rtol=1e-8):
        raise ValueError("Bad fit")
    return center, avg, w, penalty


def choose(rows, scores, rotated, prior):
    votes = Counter(map(tuple, rows))
    vals = {"plurality": [votes[tuple(r)] for r in rows]}
    for k, z in (("prior", prior), ("rotated", rotated), ("ridge", scores)):
        vals[k] = np.asarray(z)[rows].sum(1).tolist()
    return {"first": 0, **{k: int(np.argmax(a)) for k, a in vals.items()}}, vals


def persist(path, arr):
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), arr):
            raise ValueError("Changed fit")
    else:
        with path.open("xb") as f:
            np.save(f, arr, allow_pickle=False)
    return digest(path)


@torch.no_grad()
def run(features, data, serial, plain, root, paired, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, t, cfg = backbone(features, data, serial, plain, "train")
    _, x, v = backbone(features, data, serial, plain, "val")
    src = [root / "typed_draw", root / "typed_repeat_draw"]
    a, ai = inputs(src[0], "all", "plan_typed_links")
    b, bi = inputs(src[1], "all", "repeat_typed_draw")
    trained = root / "typed_fit/all/done.json"
    if not (
        v == cfg
        and a["paired"]
        == b["paired"]
        == cfg["paired"]
        == digest(paired / "paired.json")
        and a["fit"] == digest(trained)
        and tuple(digest(p / "all/done.json") for p in src) == FROZEN
        and t.shape == (10000, 1440)
        and x.shape == (500, 1440)
    ):
        raise ValueError("Wrong features")
    m = read(trained)
    keys, vocab = m["keys"], m["vocab"]
    mapping, states = grouping(keys, vocab)
    offsets = np.cumsum([0] + list(map(len, vocab)))
    out = root / "graph_ridge"
    out.mkdir(exist_ok=True)
    fit_path = out / "fit.json"
    if first or replay:
        ks, vs, y, _ = train_rows(data, paired, cfg, 10000)
        if compact([ks, vs]) != compact([keys, vocab]):
            raise ValueError("Different vocabulary")
        targets = np.zeros((len(t), len(states)), dtype=float)
        targets[np.arange(len(t))[:, None], mapping[y.numpy()]] = 1
        if not (targets.sum(1) == len(keys)).all():
            raise ValueError("Missing category")
        center, avg, w, penalty = fit(t.numpy(), targets)
        meta = {
            "penalty": penalty,
            "states": states,
            "files": {
                k: persist(out / (k + ".npy"), z)
                for k, z in (("center", center), ("mean", avg), ("weights", w))
            },
        }
        record_json(fit_path, meta)
        print("Fit", w.shape, penalty, flush=True)
    proof = read(fit_path)
    if (
        proof["states"] != states
        or set(proof["files"]) != {"mean", "center", "weights"}
        or any(digest(out / (k + ".npy")) != d for k, d in proof["files"].items())
    ):
        raise ValueError("Missing fit")
    center, avg, w = [
        np.load(out / (k + ".npy"), allow_pickle=False)
        for k in ("center", "mean", "weights")
    ]
    z = (x.numpy() - center) @ w + avg
    if not np.isfinite(z).all():
        raise ValueError("Invalid scores")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "boundary_bundles",
                "train_pair_readout",
                "local_choices",
                "plan_typed_links",
                "repeat_typed_draw",
                "repeat_typed_grade",
                "marginal_draw",
            )
        ),
        "plan": digest(SPEC),
        "fit": digest(fit_path),
        "paired": cfg["paired"],
        "sources": list(FROZEN),
        "scores": persist(out / "scores.npy", z),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        old = checked(src[0], ai, i)
        rep = checked(src[1], bi, i)
        if rep["input"] != ai[name]:
            raise ValueError("Different images")
        runs = {ALL[0]: old["plans"], **rep["plans"]}
        picks = np.array([runs[s][k]["picks"] for s, k in ORDER])
        if (picks < 0).any() or (picks >= np.diff(offsets)).any():
            raise ValueError("Invalid picks")
        cats = mapping[picks + offsets[:-1]]
        which, values = choose(cats, z[i - 1], z[(i - 1 + 250) % 500], avg)
        rows.append(
            {
                "rank": i,
                "input": [ai[name], bi[name]],
                "cats": cats.tolist(),
                "which": which,
                "values": values,
            }
        )
    if not replay:
        seal(out, meta, rows, first)
    part = "first" if first else "all"
    saved, idx = inputs(out, part, Path(__file__).stem)
    if saved != meta or any(
        checked(out, idx, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different predictions")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "replay"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
