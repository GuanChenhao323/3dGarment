"""Execute the spatial models on a common generated drawing before any grading."""

import argparse
from pathlib import Path

import torch
import transfer_typed_links as legacy
from predict_stitch_program import digest, read, record_json

from experiments.structure import predict_height_routing as spatial

old = spatial.old
dec = spatial.dec
STUDY = "execute_height"
SPEC = Path("docs/height-execution.md")
FIT = "5604f9cbde30b0f753a97a2a50ed18768871e71b2d7734ab20cb7b2053849872"
CONTROLS = {
    "regional_draw": spatial.CONTROL,
    "typed_transfer": "289d0b811536ea6c540fbef363c0c77b175b100f79cfe3ac9012c7fb2dfc5e80",
    "typed_draw": "fb6b0219a91d8e87173fff9b7ffcbcbfc4211c723ab368198d9ec2feaf0d2354",
    "draw": "0bfd4c055dd0b96767e0ef55c47d1f7da05cc49308e5b438d8636701eb9ae70d",
    "neutral_joint": "352c7da2555545694c7e709fe46e6d526c96aa1b335c83edd208e315af7bc3a9",
}
ARMS = (*spatial.ARMS, "regional")


def cache(neutral, typed):
    return {k: {**neutral[k], **typed[k]} for k in ("rules", "solutions")}


def execute(i, items, sig, decoder, bank, scores):
    pred, regional, typed, plans, raw, neutral = items
    if not (
        pred["input"] == sig["regional_draw"]
        and regional["input"] == sig["typed_draw"]
        and all(typed["input"][k] == sig[k] for k in legacy.SOURCE)
        and plans["input"] == raw["input"] == neutral["input"]["plans"]
        and neutral["input"]["draw"] == sig["draw"]
    ):
        raise ValueError("Mismatched sources")
    d = raw["drawings"][raw["owners"]["joint"]]["free"]["drawing"]
    if d["status"] != "ok":
        if typed.get("rejection") != d["status"]:
            raise ValueError("Different rejection")
        return {"rejection": d["status"]}
    joint = plans["plans"]["joint"]
    rules = {}
    for k, v in {**pred["plans"], "regional": regional["plans"]["typed"]}.items():
        z = scores[k][0][i - 1]
        if "actions" in v and dec.on_plan(decoder, v, bank, z) != v["operations"]:
            raise ValueError("Reader failed on its original plan")
        r = dec.attach(decoder, joint, bank, z)
        if (
            r["mode"] != typed["rules"]["mode"]
            or r["stitches"] != d["geometry"]["stitches"]
        ):
            raise ValueError("Address changed")
        rules[k] = r["operations"]
    if set(rules) != set(ARMS):
        raise ValueError("Missing operation vector")
    return legacy.transfer(d, cache(neutral, typed), rules)


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, archive, full, published):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = read(root / spatial.STUDY / "protocol.json")
    if source["fit"] != FIT or source["code"] != digest(Path(spatial.__file__)):
        raise ValueError("Changed classifier")
    m, scores, paired = spatial.load_bank(
        root, features, data, serial, plain, tower, cells, FIT
    )
    fit = root / "regional_fit/all"
    state = {
        k: dec.np.load(fit / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    x, _ = dec.visual(features, tower, cells, "val", 500, state)
    torch.manual_seed(dec.SEED)
    model = dec.restore(dec.regional(m["width"]), fit, "typed")
    scores["regional"] = (dec.readout(model, x).numpy(),)
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    decoder = dec.Decoder(keys, vocab)
    archives = {spatial.STUDY: archive, **CONTROLS}
    arc = {k: old.bind(root / k, h) for k, h in archives.items()}
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": archives,
        "fit": FIT,
        "paired": paired,
        "modules": [
            digest(Path(m.__file__))
            for m in (old, spatial, dec, legacy, spatial.archive)
        ],
        "helpers": dec.signature(
            (
                "plan_typed_links",
                "predict_receiver",
                "project_neutral_joint",
                "draw_conditional_links",
                "solve_local_seam_graph",
                "decode_boundary_bundles",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Protocol drift")
    if full:
        old.base.check(out, "first")
    rows = []
    for i in range(1, 501 if full else 9):
        sig = {k: v[f"case_{i:03d}.json"] for k, v in arc.items()}
        items = [old.checked(root / k, v, i) for k, v in arc.items()]
        rows.append(
            {
                "rank": i,
                "input": sig,
                **execute(i, items, sig, decoder, m["bank"], scores),
            }
        )
        if i == 8:
            spatial.archive.save(out, "first", rows, published)
        if i % 25 == 0:
            print(i, sum(r.get("computed", 0) for r in rows), flush=True)
    if full:
        spatial.archive.save(out, "all", rows, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in spatial.fit.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
