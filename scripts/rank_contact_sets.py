"""Evaluate a soft set overlap on sealed whole-graph pools, without expanding search."""

import argparse
from pathlib import Path

import numpy as np
import torch
from contact_vocabulary import contacts
from direct_gather_mode import finish
from draw_external_fronts import SAMPLE, N, images, roster
from fit_contact_images import METHODS, MODELS, network
from predict_contact_order import SOURCES
from predict_stitch_program import digest, read, record_json
from propose_contact_images import fitted, ranking
from score_anonymous_beam import shape
from seam_fragments import signature
from train_pair_readout import backbone

POOLS = ("beam", "image")
NAMES = ("mean", *METHODS)


def candidates(r):
    return {
        "beam": r["baseline"],
        "image": [
            r["paths"][str(k)] for k in r["menu"]["image"] if r["paths"][str(k)]["ok"]
        ],
    }


def soft(keys, indices, p):
    denom = len(keys) + float(p.sum())
    return (
        2 * sum(float(p[indices[k]]) for k in sorted(keys) if k in indices) / denom
        if denom
        else 0.0
    )


def choose(seq, indices, prob):
    if not seq:
        return dict.fromkeys(NAMES)
    ids = [{k for k, w in contacts(shape(item["actions"]))} for item in seq]
    base = [v["logp"] / len(v["actions"]) for v in seq]
    order = range(len(seq))
    return {
        "mean": max(order, key=base.__getitem__),
        **{
            m: max(order, key=lambda i: (soft(ids[i], indices, prob[m]), base[i]))
            for m in METHODS
        },
    }


def input_record(root, src, name, i, arm):
    if digest(root / name) != src["files"][name]:
        raise ValueError("Stale row")
    r = read(root / name)
    if (
        r["rank"] != i
        or r.get("arm", r.get("input")) != arm
        or r["source"] != src["source"]
    ):
        raise ValueError("Unpaired")
    return r


@torch.no_grad()
def run(features, data, serial, plain, fit, pred, full, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, bank, cfg = backbone(features, data, serial, plain, "train")
    _, x, _ = backbone(features, data, serial, plain, "val")
    a, b, v = fitted(fit)
    ids = {bytes.fromhex(k): j for j, k in enumerate(v["keys"])}
    state = torch.load(plain / "final.pt", map_location="cpu", weights_only=True)
    with np.load(fit / "all/labels.npz", allow_pickle=False) as z:
        y = torch.from_numpy(z["y"]).float()
    nets = {}
    for m in MODELS:
        f = fit / "all" / (m + ".pt")
        if digest(f) != b["models"][m]["weights"]:
            raise ValueError("Changed model")
        model = network(bank.size(1), len(ids))
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        nets[m] = model.eval()
    roots = (pred, full)
    u, z = [read(r / "protocol.json") for r in roots]
    pa, pb = [read(r / "all/done.json") for r in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not a["paired"] == cfg["paired"] == u["paired"] == z["paired"]
        or a["plain"] != digest(plain / "done.json")
        or u["fit"] != digest(fit / "all/done.json")
        or z["pred"] != digest(pred / "all/done.json")
        or pa["source"] != digest(pred / "protocol.json")
        or pb["source"] != digest(full / "protocol.json")
    ):
        raise ValueError("Unexpected inputs")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "contact_vocabulary",
                    "propose_contact_images",
                    "measure_external_fronts",
                    "score_contact_continuations",
                    "draw_external_fronts",
                    "train_pair_readout",
                    "fit_contact_images",
                )
            ),
            "paired": cfg["paired"],
            "external": u["external"],
            "full": digest(full / "all/done.json"),
            "data": digest(data / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot required")
    cases = roster()
    pop = y.sum(0)
    files = {}
    for arm in SOURCES:
        width = 8 if arm == "internal" else N
        for start in range(0, width if first else N * SAMPLE, width):
            if arm == "internal":
                img = x[start : start + width]
                hashes = [None] * width
            else:
                hashes, _, img = images(
                    cases[start : start + width], state, arm == "foreground"
                )
            near = torch.cdist(img, bank).argsort(dim=1, stable=True)[:, :32]
            vals = {
                "frequency": pop[None, :].expand(width, -1),
                "nearest": y[near].sum(1),
                **{m: nets[m](img) for m in MODELS},
            }
            order = {m: ranking(vals[m], pop).tolist() for m in METHODS}
            prob = {
                "frequency": vals["frequency"] / len(y),
                "nearest": vals["nearest"] / 32,
                **{m: vals[m].sigmoid() for m in MODELS},
            }
            for j, h in enumerate(hashes):
                i = j + start + 1
                name = f"{arm}_{i:03d}.json"
                prior = input_record(pred, pa, name, i, arm)
                pool = input_record(full, pb, name, i, arm)
                if h != prior["image"] or any(
                    order[m][j] != prior["picks"][m] for m in METHODS
                ):
                    raise ValueError("Changed input ranking")
                r = {
                    "rank": i,
                    "source": stamp,
                    "input": arm,
                    "pool": pb["files"][name],
                }
                for k, seq in candidates(pool).items():
                    r[k] = choose(seq, ids, {m: prob[m][j] for m in METHODS})
                dest = out / name
                if not first and start == 0:
                    if digest(dest) != pilot["files"][name] or read(dest) != r:
                        raise ValueError("Changed pilot")
                else:
                    record_json(dest, r)
                files[name] = digest(dest)
        print(arm, len(files), flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "pred", "full", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
