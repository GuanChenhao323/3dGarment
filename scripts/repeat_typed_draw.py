"""Blind structural replication with both additional seeds and immutable per-design outputs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import load
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from repeat_typed_fit import SEEDS
from seam_fragments import signature
from train_typed_links import ARMS, Slots, backbone, pool, protocol


def restore(root, data, plain, cfg, x):
    src = root / "typed_repeats"
    m = read(src / "protocol.json")
    stamp = read(src / "all/done.json")
    a = read(root / "typed_fit/all/done.json")
    if not (
        m["code"] == digest(Path(__file__).with_name("repeat_typed_fit.py"))
        and m["helpers"] == signature(m["helpers"])
        and m["plan"] == digest(Path("docs/typed-repeat.md"))
        and m["seeds"] == list(SEEDS)
        and m["paired"] == cfg["paired"]
        and m["original"][1] == digest(root / "typed_fit/all/done.json")
        and stamp["source"] == digest(src / "protocol.json")
        and stamp["n"] == 10000
        and protocol(data, plain, cfg) == read(root / "typed_fit/protocol.json")
    ):
        raise ValueError("Different training conditions")
    _, keys, vocab = load(root.parent / "fit", data, plain, cfg, x)
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, vocab, strict=True)
    ]
    decoder = Decoder(keys, vocab)
    parent = torch.tensor(a["parent"])
    scores = {}
    for seed in SEEDS:
        for arm in ARMS:
            filename = f"{seed}_{arm}"
            model = Slots(x.size(1), [range(w) for w in a["width"]])
            path = src / "all" / (filename + ".pt")
            fit = stamp["fits"][filename]
            if not (
                digest(path) == fit["weights"]
                and fit["source"] == stamp["source"]
                and len(fit["loss"]) == 18
                and np.array_equal(decoder.groups[parent.numpy()], model.group.numpy())
            ):
                raise ValueError("Changed classifier")
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            model.eval()
            z = torch.cat([model.net(x[:112]), model.net(x[112:])])
            scores[seed, arm] = z.numpy(), pool(z, parent, len(a["bank"])).numpy()
    return decoder, a["bank"], scores, m


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base, files = inputs(root / "typed_draw", "all", "plan_typed_links")
    if (
        len(x) != 500
        or base["paired"] != cfg["paired"]
        or base["fit"] != digest(root / "typed_fit/all/done.json")
    ):
        raise ValueError("Different development data")
    decoder, bank, scores, m = restore(root, data, plain, cfg, x)
    out = root / "typed_repeat_draw"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": {
            **base["helpers"],
            **m["helpers"],
            **signature(("repeat_typed_fit", "plan_typed_links")),
        },
        "plan": m["plan"],
        "fit": digest(root / "typed_repeats/all/done.json"),
        "baseline": digest(root / "typed_draw/all/done.json"),
        "paired": cfg["paired"],
    }
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    saved = {}
    for i in PILOT if first else range(1, 501):
        filename = f"case_{i:03d}.json"
        base_row = checked(root / "typed_draw", files, i)
        plans = {}
        for (seed, arm), (raw, merged) in scores.items():
            v = decoder.decode(merged[i - 1])["joint"]
            plans.setdefault(str(seed), {})[arm] = attach(decoder, v, bank, raw[i - 1])
        row = {
            "rank": i,
            "source": h,
            "input": files[filename],
            "joint": base_row["plans"]["joint"],
            "plans": plans,
        }
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / filename, row)
        saved[filename] = digest(out / filename)
        if i % 25 == 0:
            print("predicted", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
