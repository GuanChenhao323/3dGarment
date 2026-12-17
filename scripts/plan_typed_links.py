"""Decode structure by summing out operations. Attach predicted and modal instructions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import plan
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from read_bundle_roles import emit, named_keys
from seam_fragments import signature
from train_typed_links import ARMS, FIT, Slots, backbone, pool, protocol


def attach(decoder, v, bank, z):
    if "actions" not in v:
        return v
    ids = decoder.offsets[:-1] + np.asarray(v["picks"])
    masks = {}
    seams = {}
    lookup = {}
    starts = np.cumsum([0] + [max(len(e), 1) for e in bank])
    if starts[-1] != len(z) or not np.isfinite(z).all():
        raise ValueError("Wrong logit vector")
    for k, opts, j, h in zip(decoder.keys, decoder.vocab, v["picks"], ids, strict=True):
        if not j:
            continue
        option = opts[j]
        if len(k) == 1:
            masks[k] = option
            continue
        seams[k] = option
        entries = bank[h]
        a, b = starts[h : h + 2]
        pick = int(np.argmax(z[a:b]))
        mode = int(np.argmax([e[2] for e in entries]))
        for t, (i, l, _) in enumerate(option):

            def operation(index, entries=entries, t=t):
                types, logs, _ = entries[index]
                c = types[t]
                return emit((c - 2 if c > 4 else c, logs[t]), 0)

            lookup[k[0], k[1], i, l] = (operation(pick), operation(mode))
    _, stitches, _ = plan(v["actions"])
    tags = named_keys(masks, seams, stitches)
    pairs = [lookup[p, q, i, j] for p, q, _, i, j in tags]
    if len(pairs) != len(lookup) or not pairs:
        raise ValueError("Lost operation")
    predicted, modal = zip(*pairs, strict=True)
    return {
        **v,
        "stitches": stitches,
        "slots": [a[0] for a in sorted(masks)],
        "operations": list(predicted),
        "mode": list(modal),
    }


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base, files = inputs(root / "plans", "all", "plan_conditional_links")
    fit = root / "typed_fit"
    src = fit / "all"
    m = read(src / "done.json")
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
    for arm in ARMS:
        model = Slots(x.size(1), [range(j) for j in m["width"]])
        p = src / (arm + ".pt")
        if (
            digest(p) != m["fits"][arm]["hash"]
            or len(m["fits"][arm]["loss"]) != 18
            or not np.array_equal(decoder.groups[parent.numpy()], model.group.numpy())
        ):
            raise ValueError("Different classifier")
        model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        model.eval()
        z = torch.cat([model.net(x[:112]), model.net(x[112:])])
        scores[arm] = (z.numpy(), pool(z, parent, len(m["bank"])).numpy())
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **base["helpers"],
            **read(fit / "protocol.json")["helpers"],
            **signature(
                (
                    "train_typed_links",
                    "read_bundle_roles",
                    "marginal_draw",
                    "train_pair_readout",
                    "train_aligned_quotas",
                    "anonymous_pattern",
                    "edge_program",
                )
            ),
        },
        "fit": digest(src / "done.json"),
        "plan": digest(Path("docs/typed-links.md")),
        "plans": digest(root / "plans/all/done.json"),
        "paired": cfg["paired"],
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        b = checked(root / "plans", files, i)
        plans = {"joint": b["plans"]["joint"]}
        for arm, (raw, merged) in scores.items():
            v = decoder.decode(merged[i - 1])["joint"]
            plans[arm] = attach(decoder, v, m["bank"], raw[i - 1])
        rows.append({"rank": i, "input": files[f"case_{i:03d}.json"], "plans": plans})
        if i % 50 == 0:
            print(i, flush=True)
    seal(root / "typed_draw", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
