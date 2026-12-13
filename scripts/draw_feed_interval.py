"""Choose amounts to cover a common interval of latent ranks under a 3 mm seam budget."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_panel_vectors import proposals
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load
from train_signed_feed import HIGH, LOW, K

from sewable.gen.stitch_program import compact

CTX = None
ARMS = ("individual", "shared")


def cover(cdf, donor, step):
    """Longest interval whose quantile span fits two radii on every marginal."""
    n, k = cdf.shape
    if (
        not n
        or k < 2
        or donor.shape != (n,)
        or not np.isfinite(donor).all()
        or (donor <= 0).any()
        or not np.isfinite(cdf).all()
        or (np.diff(cdf) < 0).any()
        or (cdf[:, 0] < 0).any()
        or not (cdf[:, -1] == 1).all()
        or not step > 0
    ):
        raise ValueError("Invalid marginal or donor")
    starts = np.unique(np.r_[0, cdf.ravel()])
    starts = starts[starts < 1]
    ends = np.ones_like(starts)
    for row, d in zip(cdf, donor, strict=True):
        lo = row.searchsorted(starts, side="right")
        span = min(k - 1, int(6 / (d * step)))
        ends = np.minimum(ends, row[np.minimum(k - 1, lo + span)])
    # Prefer the interval centred nearest the median when masses tie.
    j = int(np.lexsort((starts, abs(ends + starts - 1), starts - ends))[0])
    left, right = starts[j], ends[j]
    low = (cdf <= left).sum(1)
    high = (cdf < right).sum(1)
    if (
        right <= left
        or (low > high).any()
        or ((high - low) * donor * step > 6 + 1e-8).any()
    ):
        raise ValueError("Infeasible interval")
    return (low + high) / 2, [float(left), float(right)]


def choose(laws, rules, free):
    index = [(i, r[1]) for i, r in enumerate(rules) if r]
    if not index:
        return {k: rules for k in ARMS}, {}
    step = (HIGH - LOW) / (K - 1)
    mass = np.exp(np.array([laws["image"][i][j] for i, j in index]))
    if mass.shape != (len(index), K) or not np.allclose(
        mass.sum(1), 1, atol=1e-8, rtol=0
    ):
        raise ValueError("Missing conditional law")
    cdf = mass.cumsum(1)
    cdf /= cdf[:, -1:]
    donor = np.array([free[i][j] for i, j in index])
    z = [cover(row[None], donor[i : i + 1], step) for i, row in enumerate(cdf)]
    common, limits = cover(cdf, donor, step)
    out = {m: list(rules) for m in ARMS}
    for k, (i, j) in enumerate(index):
        median = 1 - LOW - (cdf[k] < 0.5).sum() * step
        if abs(1 / rules[i][2] - median) > 1e-8:
            raise ValueError("Median changed")
        for name, center in (("individual", z[k][0][0]), ("shared", common[k])):
            r = float(np.clip(1 / (1 - LOW - center * step), 1.1, 3))
            if abs(r - rules[i][2]) > 1e-10:
                out[name][i] = ["gather", j, r]
    return out, {"shared": limits, "individual": [x[1] for x in z]}


@torch.no_grad()
def worker(task):
    path, info, t, vec, entry, laws = task
    net, x, cls, model = CTX
    draft = vec["drafts"]["free"]
    codes, intervals = choose(laws, entry["rules"], draft.get("before", []))
    cache = {compact(entry["rules"]): "base"}
    entries = {}
    owners = {}
    for m, c in codes.items():
        key = compact(c)
        if key not in cache:
            i = info["rank"]
            a = proposals(net, x[i - 1 : i], t, model, cls, draft["drawing"], c)
            z = a["late"]
            if (
                a["free"] != draft
                or z["before"] != draft["before"]
                or z["vectors"] != draft["vectors"]
            ):
                raise ValueError("Changed coordinates before closure")
            d = z["drawing"]
            entries[m] = {
                "rules": c,
                "drawing": d,
                "solution": solve(d, {"independent": c})["independent"],
            }
            cache[key] = m
        owners[m] = cache[key]
    record_json(
        path,
        json.loads(
            compact(
                {**info, "entries": entries, "owners": owners, "intervals": intervals}
            )
        ),
    )
    return path.name, digest(path)


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    pred,
    vec,
    draw,
    probe,
    out,
    first,
    workers,
):
    global CTX
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    model, small = load(weights, cfg, plain, relations, fit)
    CTX = net, x, heads(relations, plain, cfg), model
    roots = (pred, vec, draw, probe)
    names = (
        "predict_completed_pairs",
        "draw_panel_vectors",
        "draw_signed_feed",
        "probe_feed_images",
    )
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or meta[1]["fit"] != digest(weights / "done.json")
        or cfg["paired"] != meta[0]["paired"]
        or meta[3]["draw"] != digest(draw / "all/done.json")
        or meta[2]["pred"] != digest(pred / "all/done.json")
        or meta[2]["base"] != digest(vec / "all/done.json")
    ):
        raise ValueError("Different archives")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **signature(
                    (
                        *names,
                        "draw_live_address",
                        "train_signed_feed",
                        "train_panel_vectors",
                        "train_pair_readout",
                        "predict_receiver",
                    )
                ),
            },
            "paired": cfg["paired"],
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        p, v, b, a = [checked(d, k, i) for d, k in zip(roots, h, strict=True)]
        hashes = [ff[f] for ff in h]
        if (
            b["input"] != hashes[0]
            or b["base"] != hashes[1]
            or a["input"] != hashes[2]
            or v["path"] != p["input"]
        ):
            raise ValueError("Different actions")
        block = b["paths"]["plain"]
        info = {"rank": i, "source": stamp, "input": hashes}
        tasks.append(
            (
                out / f,
                info,
                selected(p["plain"]),
                v,
                block["entries"][block["owners"]["separate"]],
                a["probabilities"],
            )
        )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for k, v in pool.map(worker, tasks):
            files[k] = v
            if len(files) % 50 == 0:
                print(len(files), flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "weights",
        "pred",
        "vec",
        "draw",
        "probe",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
