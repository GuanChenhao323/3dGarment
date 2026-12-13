"""Choose count-diverse panel proposals under the previous Local cap with frozen image scores."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from audit_sewn_order import sewn
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_kernel_orders import choices
from draw_port_stream import checked
from panel_quota import allocate
from predict_completed_pairs import restore
from predict_graph_kernel import REG, fit
from predict_panel_paths import sources
from predict_panel_splices import logscore
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from train_pair_readout import backbone

POOLS = ("old", "local", "quota")
MODES = tuple(a + "_" + p for a in ("native", "order") for p in POOLS)


def lists(n, l, keep, extra):
    return {
        "old": list(range(n)),
        "local": list(range(n + l)),
        "quota": [*range(n), *[n + j for j in keep], *range(n + l, n + l + extra)],
    }


def select(actions, scores, pools):
    picks = {}
    memo = {}

    def order(j):
        if j not in memo:
            memo[j] = sewn(shape(actions[j]), True)
        return memo[j]

    for mode, indices in pools.items():
        native = sorted(indices, key=lambda j: -scores[j][0])
        winner = max(native, key=lambda j: sum(scores[j]))
        picks["native_" + mode] = native[0]
        picks["order_" + mode] = next(j for j in native if order(j) == order(winner))
    return picks


def predict(raw, previous, kernel, net, image, rank, i):
    local = previous["paths"]["local"]
    paths = [a for _, a in raw]
    kept, extra, capacity = allocate(paths, local)
    keep = [j for j, r in enumerate(local) if r in kept]
    if extra:
        pred = logscore(net, image, [r["actions"] for r in extra])
        for row, v in zip(extra, pred, strict=True):
            row["native"] = v
    actions = paths + [r["actions"] for r in local + extra]
    pools = lists(len(raw), len(local), keep, len(extra))
    scores = [[w, kernel["scores"][j][2]] for j, (w, _) in enumerate(raw)]
    scores.extend([r["native"], rank(i, r["actions"])[1]] for r in local + extra)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    picks = select(actions, scores, pools)
    j = previous["picks"]["local"]
    if (
        picks["native_local"] != (len(raw) + j if j >= 0 else 0)
        or picks["order_old"] != choices(raw, kernel)["order"]
        or picks["native_old"] != 0
    ):
        raise ValueError("Changed controls")
    return {
        "extra": extra,
        "keep": keep,
        "capacity": capacity,
        "picks": picks,
        "scores": scores,
        "actions": {m: actions[k] for m, k in picks.items()},
    }


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    prior,
    trained,
    guide,
    votes,
    draw,
    pred,
    kernel,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, y, c = backbone(features, data, serial, plain, "val")
    names = (
        "guide_openings",
        "predict_fragment_votes",
        "draw_fragment_votes",
        "predict_panel_interfaces",
        "predict_graph_kernel",
    )
    roots = [guide, votes, draw, pred, kernel]
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or c != cfg
        or meta[3]["weights"] != digest(trained / "done.json")
        or meta[4]["inputs"][:3] != meta[3]["inputs"]
        or meta[4]["paired"] != cfg["paired"]
        or len(x) != 10000
        or len(y) != 500
        or meta[0]["train"] != cfg["images"]
        or meta[1]["data"] != digest(data / "protocol.json")
        or meta[3]["inputs"] != [digest(p / "all/done.json") for p in roots[:3]]
        or read(data / "protocol.json")["files"]["shapes.npz"]
        != digest(data / "shapes.npz")
    ):
        raise ValueError("Wrong split")
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        steps = a["steps"][:, 0]
        seq = [steps[i:j].tolist() for i, j in pairwise(a["offsets"])]
    # Always fit the same estimator, independent of the number of rows to save.
    rank, size = fit(seq, x, y)
    if size != meta[4]["vocab"] or meta[4]["regularization"] != REG:
        raise ValueError("Different image regression")
    nets, _ = restore(trained, prior, cfg, y, False)
    net = nets["detached"][0]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "score_anonymous_beam",
                    "audit_sewn_order",
                    "stitch_topology",
                    "panel_interfaces",
                    "panel_quota",
                    "draw_kernel_orders",
                    "predict_panel_splices",
                    "predict_panel_paths",
                    "predict_completed_pairs",
                    "probe_opening_bits",
                    "train_pair_readout",
                    "anonymous_pattern",
                )
            ),
            "n": len(x),
            "vocab": size,
            "regularization": REG,
            "images": cfg["images"],
            "paired": cfg["paired"],
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        records = [checked(p, l, i) for p, l in zip(roots, h, strict=True)]
        hh = [l[f] for l in h]
        g, v, d, z, k = records
        if z["input"] != hh[:3] or k["input"][:3] != hh[:3]:
            raise ValueError("Changed source")
        row = predict(sources(g, v, d), z, k, net, y[i - 1 : i], rank, i - 1)
        record_json(out / f, {"rank": i, "input": hh, "source": stamp, **row})
        files[f] = digest(out / f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "prior",
        "trained",
        "guide",
        "votes",
        "draw",
        "pred",
        "kernel",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
