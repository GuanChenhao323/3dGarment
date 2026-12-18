"""Seal graph normalization plans from images without reference access."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import load
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_graph_normalization import ARMS, FIT, Search, Slots, backbone, stamp

BASE = "ba255856330d6335df1b80054a2685f8ede2519a518cbff4db827e2049031ec1"


def membership(search, plan, logits, cache):
    if "actions" not in plan:
        return 0
    ids = search.offsets[:-1] + np.array(plan["picks"])
    trial = search.unpack(ids, *search.costs(logits))
    if (
        trial["actions"] != plan["actions"]
        or abs(trial["fine"] - plan["regret"]) > 1.0e-5
    ):
        raise ValueError("Plan drift")
    return int(tuple(search.codes[ids]) not in cache)


@torch.no_grad()
def run(features, data, serial, plain, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = root / "normalization_fit/all"
    out = root / "normalization_plans"
    m = read(src / "done.json")
    old, ff = inputs(root / "plans", "all", "plan_conditional_links")
    if not (
        len(x) == 500
        and old["paired"] == cfg["paired"]
        and old["fit"] == digest(root.parent / "fit/all/done.json") == FIT
        and digest(root / "plans/all/done.json") == BASE
        and read(src.parent / "protocol.json") == stamp(data, plain, cfg)
        and m["source"] == digest(src.parent / "protocol.json")
        and m["n"] == 10000
        and m["orders"] == cfg["orders"]
    ):
        raise ValueError("Wrong training run")
    original, keys, vocab = load(root.parent / "fit", data, plain, cfg, x)
    if list(map(tuple, m["keys"])) != keys or m["vocab"] != vocab:
        raise ValueError("Menus changed")
    search = Search(keys, vocab)
    cache = set(map(tuple, m["catalog"]))
    nets = {"joint": original}
    for arm in ARMS:
        file = src / (arm + ".pt")
        if m["fits"][arm]["weights"] != digest(file):
            raise ValueError("Wrong weights")
        net = Slots(x.size(1), vocab)
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        nets[arm] = net.eval()
    scores = {
        k: torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
        for k, net in nets.items()
    }
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **old["helpers"],
            **stamp(data, plain, cfg)["helpers"],
            **signature(
                ("train_graph_normalization", "boundary_bundles", "marginal_draw")
            ),
        },
        "fit": digest(src / "done.json"),
        "paired": cfg["paired"],
        "base": BASE,
        "spec": stamp(data, plain, cfg)["spec"],
    }
    if replay:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Wrong protocol")
    rows = []
    for i in PILOT if first else range(1, 501):
        b = checked(root / "plans", ff, i)["plans"]["joint"]
        plans = {"joint": b}
        for arm in ARMS:
            plans[arm] = search.decode(scores[arm][i - 1])["joint"]
        outside = {
            k: membership(search, v, scores[k][i - 1], cache) for k, v in plans.items()
        }
        row = {
            "rank": i,
            "input": ff[f"case_{i:03d}.json"],
            "plans": plans,
            "outside": outside,
        }
        if replay and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Replay mismatch")
        rows.append(row)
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
