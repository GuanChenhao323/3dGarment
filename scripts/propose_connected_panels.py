"""Blind connected proposals with identical image neighbors and 64 slots."""

import argparse
import json
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_panel_splices import logscore
from predict_stitch_program import digest, read, record_json
from probe_opening_bits import canonical
from seam_fragments import signature
from swap_connected_panels import library, proposals
from torch.nn import functional as F
from train_pair_readout import backbone


@torch.no_grad()
def run(features, data, serial, plain, previous, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, h = inputs(previous, "all", "predict_panel_splices")
    net, x, cfg = backbone(features, data, serial, plain, "val")
    _, bank, other = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg != other
        or m["data"] != digest(data / "protocol.json")
        or m["model"] != digest(plain / "done.json")
        or read(data / "protocol.json")["files"]["shapes.npz"]
        != digest(data / "shapes.npz")
        or (m["cap"], m["sources"], len(x), len(bank)) != (64, 32, 500, 10000)
    ):
        raise ValueError("Changed benchmark")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        toks = z["steps"][:, 0]
        train = [toks[i:j].tolist() for i, j in pairwise(z["offsets"])]
    keys = [tuple(canonical(t)) for t in train]
    known = set(keys)
    if len(known) != m["unique"]:
        raise ValueError("Changed sequences")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m["helpers"],
                **signature(
                    (
                        "score_anonymous_beam",
                        "swap_connected_panels",
                        "connected_seam_cuts",
                        "stitch_topology",
                        "predict_panel_splices",
                    )
                ),
            },
            "train": m["data"],
            "paired": m["paired"],
            "input": digest(previous / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "propose_connected_panels")[1]
    sim = F.normalize(x) @ F.normalize(bank).T
    files = {}

    @lru_cache(maxsize=512)
    def get(j):
        return library(train[j])

    for i in range(8 if first else 500):
        f = f"case_{i + 1:03d}.json"
        prev = checked(previous, h, i + 1)
        ids = {}
        for j in sim[i].argsort(descending=True, stable=True).tolist():
            ids.setdefault(keys[j], j)
            if len(ids) == 32:
                break
        src = list(ids.values())
        if src != prev["retrieved"]:
            raise ValueError("Different neighbors")
        db = {j: get(j) for j in src}
        beam = list(proposals(src, sim[i].tolist(), db, known, 64))
        if beam:
            logits = logscore(net, x[i : i + 1], [v["actions"] for v in beam])
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite ranking")
            for v, score in zip(beam, logits, strict=True):
                v["score"] = score
        row = {
            "source": stamp,
            "rank": i + 1,
            "input": h[f],
            "retrieved": src,
            "beam": beam,
        }
        record_json(out / f, json.loads(json.dumps(row)))
        files[f] = digest(out / f)
        if i < 8 and not first and files[f] != pilot[f]:
            raise ValueError("Changed proposals")
        if i < 8 or (i + 1) % 25 == 0:
            print(i + 1, len(beam), flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "previous", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
