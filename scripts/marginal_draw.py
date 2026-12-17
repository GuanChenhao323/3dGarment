"""Blind degree-count medians from the original image planner and training histogram."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import load
from check_slot_incidence import signature_key, trace
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import FIT, Search
from scipy.special import softmax
from seam_fragments import signature
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact

METHODS = ("joint", "marginal", "rotated", "training")


def histogram(degrees, n):
    if len(degrees) == 0 or min(degrees) < 0 or max(degrees) >= n:
        raise ValueError("Degree outside support")
    return np.bincount(degrees, minlength=n)


def examples(data, cfg, n):
    p = data / "shapes.npz"
    m = read(data / "protocol.json")
    if m["paired"] != cfg["paired"] or m["files"][p.name] != digest(p) or m["pilot"]:
        raise ValueError("Different training data")
    with np.load(p, allow_pickle=False) as z:
        offsets = z["offsets"]
        seq = z["steps"][:, 0]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(seq):
        raise ValueError("Wrong training size")
    counts = []
    for i, j in itertools.pairwise(offsets):
        counts.append(histogram(signature_key(trace(seq[i:j].tolist())), n))
    return np.array(counts), offsets


def probabilities(search, z, n):
    ans = []
    for k, v, start, end in zip(
        search.keys, search.vocab, search.offsets[:-1], search.offsets[1:], strict=True
    ):
        if len(k) != 1:
            continue
        if v[0] or any(not x for x in v[1:]):
            raise ValueError("Ambiguous absent slot")
        degrees = [sum(x) for x in v[1:]]
        p = softmax(np.asarray(z[start:end], dtype=float))
        ans.append(np.bincount(degrees, weights=p[1:], minlength=n))
    return np.array(ans)


def marginals(p):
    """Rows are optional slots. Missing probability is absence, not degree zero."""
    if (
        p.ndim != 2
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p.sum(1) > 1 + 1e-10).any()
    ):
        raise ValueError("Invalid slot")
    m, n = p.shape
    pmf = np.zeros((n, m + 1))
    pmf[:, 0] = 1.0
    for row in np.clip(p, 0, 1):
        inc = pmf[:, :-1] * row[:, None]
        pmf *= 1 - row[:, None]
        pmf[:, 1:] += inc
    if not np.allclose(pmf.sum(1), 1) or not np.allclose(
        pmf @ np.arange(m + 1), p.sum(0)
    ):
        raise ValueError("Bad convolution")
    return pmf


def median(pmf):
    return (np.cumsum(pmf, axis=1) < 0.5).sum(1)


def size(keys, vocab):
    return 1 + max(
        sum(v) for k, opts in zip(keys, vocab, strict=True) if len(k) == 1 for v in opts
    )


def replay(search, z, b, n):
    item = search.unpack(search.offsets[:-1] + b["picks"], *search.costs(z))
    if item["actions"] != b["actions"] or abs(item["fine"] - b["regret"]) > 1e-5:
        raise ValueError("Different planner")
    return histogram(signature_key(trace(b["actions"])), n)


def seal(out, stamp, rows, first, extra=None):
    old = None if first else inputs(out, "first", Path(stamp["code_name"]).stem)[1]
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    for r in rows:
        i = r["rank"]
        name = f"case_{i:03d}.json"
        row = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if old and i in PILOT and row != checked(out, old, i):
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, extra)


@torch.no_grad()
def run(features, data, serial, plain, fit, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, f = inputs(root / "plans", "all", "plan_conditional_links")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    if (
        len(x) != 500
        or m["fit"] != FIT
        or digest(fit / "all/done.json") != FIT
        or cfg["paired"] != m["paired"]
    ):
        raise ValueError("Changed source")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    search = Search(keys, vocab)
    n = size(keys, vocab)
    y, _ = examples(data, cfg, n)
    prior = np.sort(y, axis=0)[(len(y) - 1) // 2]
    out = root / "marginal_draw"
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/profile-prediction.md")),
        "training": digest(data / "protocol.json"),
        "fit": FIT,
        "plans": digest(root / "plans/all/done.json"),
        "bins": n,
        "slots": int(sum(search.panels)),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "check_slot_incidence",
                    "plan_conditional_links",
                    "boundary_bundles",
                    "propose_bundle_graphs",
                )
            ),
        },
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        b = checked(root / "plans", f, i)["plans"]["joint"]
        v = replay(search, z[i - 1], b, n)
        predictions = {"joint": v.tolist(), "training": prior.tolist()}
        for method, j in (("marginal", i - 1), ("rotated", (i - 1 + 250) % 500)):
            pmf = marginals(probabilities(search, z[j], n))
            predictions[method] = median(pmf).tolist()
        rows.append({"rank": i, "input": f[f"case_{i:03d}.json"], "pred": predictions})
    seal(out, stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
