"""Generate plans using only the projected image and aligned or shifted detail bands."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from decode_regional_programs import check, readout, restore
from draw_forest_programs import batch
from draw_port_stream import checked
from local_choices import FROZEN
from plan_conditional_links import private
from plan_typed_links import attach
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from seam_fragments import signature
from seam_owners import presence
from train_spatial_panels import ARMS, SEED, channels, combine, spatial
from train_spatial_panels import stamp as training
from train_typed_links import FIT, Slots, backbone, pool, protocol


@torch.no_grad()
def run(features, data, serial, plain, root, bands, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base, files = inputs(root / "plans", "all", "plan_conditional_links")
    fit = root / "typed_fit"
    src = fit / "all"
    m = read(src / "done.json")
    new = root / "spatial_fit"
    info = read(new / "protocol.json")
    model_info = read(new / "all/done.json")
    original, plans_index = inputs(root / "typed_draw", "all", "plan_typed_links")
    if (
        digest(new / "all/done.json")
        != "a78201370e4375ba71fb2ed51791cbac62b79a06ddcd5ccaea6f971a1faa8d7b"
        or info != training(root, features, bands, cfg)
        or any(
            m[k] != model_info[k]
            for k in ("keys", "vocab", "bank", "width", "parent", "orders", "stats")
        )
        or info["paired"] != cfg["paired"]
        or model_info["source"] != digest(new / "protocol.json")
        or model_info["n"] != 10000
        or original["fit"] != digest(src / "done.json")
        or digest(root / "typed_draw/all/done.json") != FROZEN[0]
    ):
        raise ValueError("Changed training")
    old = read(root.parent / "fit/all/done.json")
    if not (
        protocol(data, plain, cfg) == read(fit / "protocol.json")
        and m["source"] == digest(fit / "protocol.json")
        and m["n"] == 10000
        and m["orders"] == cfg["orders"]
        and len(x) == 500
        and base["paired"] == cfg["paired"]
        and base["fit"] == FIT == digest(root.parent / "fit/all/done.json")
        and old["keys"] == m["keys"]
        and old["vocab"] == m["vocab"]
    ):
        raise ValueError("Different training or features")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    decoder = Decoder(keys, vocab)
    verifier = Search(keys, vocab)
    parent = torch.tensor(m["parent"])
    scores = {}
    path = new / "all"
    state = {}
    for k in ("mean", "std"):
        p = path / (k + ".npy")
        if digest(p) != model_info["state"][k]:
            raise ValueError("Changed training normalization")
        state[k] = np.load(p, allow_pickle=False)
    maps, _ = channels(features, bands, cfg, "val", False, state)
    for arm in (*ARMS, "rotate"):
        torch.manual_seed(SEED)
        net = spatial(m["width"])
        if not np.array_equal(decoder.groups[parent.numpy()], net.group.numpy()):
            raise ValueError("Different groups")
        net = restore(net, path, "fine" if arm == "rotate" else arm)
        z = readout(net, combine(x, maps, arm))
        scores[arm] = (z.numpy(), pool(z, parent, len(m["bank"])).numpy())
    base_net = Slots(x.size(1), [range(j) for j in m["width"]])
    z = readout(restore(base_net, src, "typed", old=True), x)
    base_scores = {"base_typed": pool(z, parent, len(m["bank"])).numpy()}
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **base["helpers"],
            **read(fit / "protocol.json")["helpers"],
            **signature(
                (
                    "train_typed_links",
                    "train_spatial_panels",
                    "decode_regional_programs",
                    "propose_bundle_graphs",
                    "train_regional_programs",
                    "pool_fold_bands",
                    "seam_owners",
                    "plan_typed_links",
                    "draw_forest_programs",
                    "local_choices",
                    "read_bundle_roles",
                    "marginal_draw",
                    "train_pair_readout",
                    "train_aligned_quotas",
                    "anonymous_pattern",
                    "edge_program",
                )
            ),
        },
        "fit": digest(new / "all/done.json"),
        "original": FROZEN[0],
        "plan": info["plan"],
        "plans": digest(root / "plans/all/done.json"),
        "paired": cfg["paired"],
    }

    def one(i):
        name = f"case_{i:03d}.json"
        prior = checked(root / "typed_draw", plans_index, i)
        if prior["input"] != files[name]:
            raise ValueError("Unpaired cases")
        plans = {"base_typed": prior["plans"]["typed"]}
        local = {}
        for arm, (raw, merged) in scores.items():
            v = decoder.decode(merged[i - 1])["joint"]
            plans[arm] = attach(decoder, v, m["bank"], raw[i - 1])
            check(verifier, m["bank"], plans[arm], raw[i - 1], merged[i - 1])
        for arm, z0 in {**base_scores, **{k: t[1] for k, t in scores.items()}}.items():
            local[arm] = {
                "present": presence(decoder, z0[i - 1]),
                "rotated": presence(decoder, z0[(i - 1 + 250) % 500]),
            }
            if "actions" in plans[arm]:
                chosen = sorted(
                    k[0]
                    for k, j in zip(decoder.keys, plans[arm]["picks"], strict=True)
                    if len(k) == 1 and j
                )
                if chosen != plans[arm]["slots"]:
                    raise ValueError("Roster changed")
        return {
            "plans": plans,
            "input": plans_index[name],
            "local": local,
        }

    batch(root / "spatial_draw", stamp, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "bands"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
