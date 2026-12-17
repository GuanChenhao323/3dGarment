"""Recover blind pre-cover choices from nine fitted heads on the same image."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from repeat_typed_draw import restore
from repeat_typed_fit import ARMS, SEED
from seam_fragments import signature
from train_typed_links import Slots, backbone, pool

LEVELS = ("emitted", "top_one", "top_two", "vocabulary")
FROZEN = (
    "fb6b0219a91d8e87173fff9b7ffcbcbfc4211c723ab368198d9ec2feaf0d2354",
    "bd732b901d7a59c236d4de5b08722025b7607d81bbceeaa14c282fc0458e0324",
)


def recover(decoder, bank, runs, scores, i):
    depth = np.full(len(decoder.ind), 3, dtype=np.int8)
    if set(scores) != {(int(s), k) for s, models in runs.items() for k in models}:
        raise ValueError("Different trained conditions")
    for (seed, k), (raw, z) in scores.items():
        v = runs[str(seed)][k]
        p = decoder.offsets[:-1] + np.array(v["picks"])
        w = decoder.unpack(p, *decoder.costs(z[i - 1]))
        if w["actions"] != v["actions"] or abs(w["fine"] - v["regret"]) > 1e-5:
            raise ValueError("Different drawing or objective")
        replay = attach(decoder, w, bank, raw[i - 1])
        if any(replay[t] != v[t] for t in ("stitches", "slots", "operations", "mode")):
            raise ValueError("Different operations")
        depth[p] = 0
        # The stable tie break within a group is the vocabulary index.
        order = np.lexsort((-z[i - 1], decoder.groups))
        for j in (1, 0):
            ix = order[decoder.offsets[:-1][np.diff(decoder.offsets) > j] + j]
            depth[ix] = np.minimum(depth[ix], j + 1)
    return {
        key: np.flatnonzero(depth == j).tolist() for j, key in enumerate(LEVELS[:-1])
    }


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = [root / "typed_draw", root / "typed_repeat_draw"]
    a, ai = inputs(src[0], "all", "plan_typed_links")
    b, bi = inputs(src[1], "all", "repeat_typed_draw")
    fit = root / "typed_fit/all"
    m = read(fit / "done.json")
    if not (
        tuple(digest(p / "all/done.json") for p in src) == FROZEN
        and a["paired"] == b["paired"] == cfg["paired"]
        and len(x) == 500
        and b["baseline"] == FROZEN[0]
        and a["fit"] == digest(fit / "done.json")
        and b["fit"] == digest(root / "typed_repeats/all/done.json")
    ):
        raise ValueError("Unpaired inputs")
    dec, bank, scores, _ = restore(root, data, plain, cfg, x)
    search = Search(dec.keys, dec.vocab)
    for k in ARMS:
        net = Slots(x.size(1), [range(j) for j in m["width"]])
        file = fit / (k + ".pt")
        if digest(file) != m["fits"][k]["hash"]:
            raise ValueError("Old weights")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        z = torch.cat([net.net(x[:112]), net.net(x[112:])])
        scores[SEED, k] = (
            z.numpy(),
            pool(z, torch.tensor(m["parent"]), len(bank)).numpy(),
        )
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(
                ("plan_typed_links", "repeat_typed_draw", "propose_bundle_graphs")
            ),
        },
        "plan": digest(Path("docs/local-recombination.md")),
        "paired": cfg["paired"],
        "sources": list(FROZEN),
        "fit": a["fit"],
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        filename = f"case_{i:03d}.json"
        old = checked(src[0], ai, i)
        rep = checked(src[1], bi, i)
        if rep["input"] != ai[filename]:
            raise ValueError("Wrong design")
        runs = {str(SEED): {k: old["plans"][k] for k in ARMS}, **rep["plans"]}
        rows.append(
            {
                "rank": i,
                "input": [ai[filename], bi[filename]],
                "choices": recover(search, bank, runs, scores, i),
            }
        )
    seal(root / "local_choices", meta, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
