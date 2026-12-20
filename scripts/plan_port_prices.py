"""Predict with incidence prices used during training and the unchanged exact cover decoder."""

import argparse
from base64 import b64encode
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_forest_programs import batch
from draw_port_stream import checked
from local_choices import FROZEN
from plan_conditional_links import private
from plan_typed_links import attach
from predict_stitch_program import digest, read
from seam_fragments import signature
from seam_owners import presence
from train_port_prices import ARMS_PLUS, ORIGINAL
from train_typed_links import ARMS, FIT, Slots, backbone, pool, protocol


@torch.no_grad()
def run(features, data, serial, plain, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base, files = inputs(root / "plans", "all", "plan_conditional_links")
    fit = root / "typed_fit"
    src = fit / "all"
    m = read(src / "done.json")
    new = root / "port_price_fit"
    info = read(new / "protocol.json")
    model_info = read(new / "all/done.json")
    original, plans_index = inputs(root / "typed_draw", "all", "plan_typed_links")
    if (
        digest(src / "done.json") != ORIGINAL
        or info["helpers"] != signature(info["helpers"])
        or info["code"] != digest(Path("scripts/train_port_prices.py"))
        or info["plan"] != digest(Path("docs/port-prices.md"))
        or info["original"][1] != digest(src / "done.json")
        or info["paired"] != cfg["paired"]
        or model_info["source"] != digest(new / "protocol.json")
        or model_info["n"] != 10000
        or set(model_info["fits"]) != set(ARMS_PLUS)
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
    parent = torch.tensor(m["parent"])
    scores = {}
    base_scores = {}
    for arm in ARMS_PLUS:
        model = Slots(x.size(1), [range(j) for j in m["width"]])
        p = new / "all" / (arm + ".pt")
        if (
            model_info["fits"][arm]["weights"] != arm
            or digest(p) != model_info["fits"][arm]["hash"]
            or len(model_info["fits"][arm]["loss"]) != 18
            or not np.array_equal(decoder.groups[parent.numpy()], model.group.numpy())
        ):
            raise ValueError("Different classifier")
        model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        model.eval()
        z = torch.cat([model.net(x[:112]), model.net(x[112:])])
        scores[arm] = (z.numpy(), pool(z, parent, len(m["bank"])).numpy())
        if arm == "batch":
            continue
        f = src / (arm + ".pt")
        if digest(f) != m["fits"][arm]["hash"]:
            raise ValueError("Wrong baseline")
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        old_z = torch.cat([model.net(x[:112]), model.net(x[112:])])
        base_scores["base_" + arm] = pool(old_z, parent, len(m["bank"])).numpy()
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **base["helpers"],
            **read(fit / "protocol.json")["helpers"],
            **signature(
                (
                    "train_typed_links",
                    "train_port_prices",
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
        plans = {"base_" + a: prior["plans"][a] for a in ARMS}
        if first:
            for arm, old_scores in base_scores.items():
                original_plan = decoder.decode(old_scores[i - 1])["joint"]
                if original_plan.get("picks") != plans[arm].get("picks"):
                    raise ValueError("Different original picks")
        local = {}
        for arm, (raw, merged) in scores.items():
            v = decoder.decode(merged[i - 1])["joint"]
            plans[arm] = attach(decoder, v, m["bank"], raw[i - 1])
        for arm, z0 in {**base_scores, **{k: t[1] for k, t in scores.items()}}.items():
            local[arm] = {
                "present": presence(decoder, z0[i - 1]),
                "logits": b64encode(z0[i - 1].astype("<f4").tobytes()).decode("ascii"),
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

    batch(root / "port_price_draw", stamp, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
