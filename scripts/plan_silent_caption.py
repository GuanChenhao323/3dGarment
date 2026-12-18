"""Withhold descriptions from a frozen model and transfer only the text-induced change."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import backbone, load
from compare_vertex_transfer import inputs
from decode_caption_topology import predict
from decode_quadrant_plans import MIXED, evidence
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import FIT, Search
from seam_fragments import signature
from train_caption_topology import PLAN, WIDTH, create, fuse, verify

SPEC = Path("docs/silent-caption.md")
OLD = "a8b819110fcb36a2ed3020cf1cfe9a0d939088c8d6db59c933365b237ecca758"
TRAIN = "87cd9626ec8f88b0371c4acb46f8c6ac0b0c1a29bbdd62c68ba16caefecb090a"
METHODS = ("joint", "silent", "caption", "shift", "transfer", "placebo")


def scores(joint, silent, caption, shift, present):
    j, s, c, t = [
        np.asarray(v, dtype=np.float64) for v in (joint, silent, caption, shift)
    ]
    if not (
        j.ndim == 1
        and j.shape == s.shape == c.shape == t.shape
        and np.isfinite([j, s, c, t]).all()
    ):
        raise ValueError("Bad score vectors")
    if not present and not (np.array_equal(s, c) and np.array_equal(s, t)):
        raise ValueError("Missing caption changed output")
    return {
        "joint": j,
        "silent": s,
        "caption": c,
        "shift": t,
        "transfer": j + (c - s),
        "placebo": j + (t - s),
    }


def choose(search, old, z):
    selected = {}
    for k in METHODS:
        if k in ("joint", "caption", "shift"):
            v = old["plans"][k]
        elif old["available"]:
            v = search.decode(z[k])["joint"]
        else:
            v = old["plans"]["caption" if k == "silent" else "joint"]
        evidence(search, z[k], v)
        if "actions" in v:
            ids = search.offsets[:-1] + v["picks"]
            if search.unpack(ids, *search.costs(z[k]))["actions"] != v["actions"]:
                raise ValueError("Corrupt action stream")
        selected[k] = v
    return selected


@torch.no_grad()
def run(features, data, serial, plain, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p = root / "caption_topology_plans"
    src = root / "caption_topology_fit"
    out = root / "silent_plans"
    m, f = inputs(p, "all", "decode_caption_topology")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    spec = read(src / "protocol.json")
    if not (
        digest(p / "all/done.json") == OLD
        and digest(src / "all/done.json") == m["fit"] == TRAIN
        and len(x) == 500
        and spec["paired"] == cfg["paired"] == m["paired"]
        and m["baseline"] == MIXED
        and digest(root.parent / "fit/all/done.json") == spec["fit"] == FIT
        and digest(PLAN) == m["plan"]
        and spec["code"] == digest(Path("scripts/train_caption_topology.py"))
    ):
        raise ValueError("Different source")
    verify(root, spec, cfg, False)
    orig, keys, vocab = load(root.parent / "fit", data, plain, cfg, x)
    cap = create(x.size(1), vocab)
    cap.load_state_dict(
        torch.load(src / "all/caption.pt", map_location="cpu", weights_only=True)
    )
    img = predict(orig, x)
    silent = predict(cap, fuse(x, x.new_zeros(len(x), WIDTH)))
    search = Search(keys, vocab)
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "decode_caption_topology",
                    "train_caption_topology",
                    "marginal_draw",
                    "propose_bundle_graphs",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                )
            ),
        },
        "paired": cfg["paired"],
        "spec": digest(SPEC),
        "fit": TRAIN,
        "original": OLD,
    }
    if replay:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Changed study")
    rows = []
    for i in PILOT if first else range(1, 501):
        old = checked(p, f, i)
        z = scores(
            img[i - 1],
            silent[i - 1],
            old["logits"]["caption"],
            old["logits"]["shift"],
            old["available"],
        )
        plans = choose(search, old, z)
        row = {
            "rank": i,
            "input": f[f"case_{i:03d}.json"],
            "available": old["available"],
            "plans": plans,
            "joint": z["joint"].tolist(),
            "silent": z["silent"].tolist(),
        }
        if replay and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed replay")
        rows.append(row)
    if not first and sum(r["available"] for r in rows) != 337:
        raise ValueError("Changed description coverage")
    if not replay:
        seal(out, meta, rows, first)
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
