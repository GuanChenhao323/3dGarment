"""Use the sealed response to a single gather request before or after drawing."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_count_conditioned as timing
from experiments.structure import grade_one_gather as responses
from experiments.structure import one_gather as ask

prior = timing.prior
train = timing.train
draw = timing.draw
store = timing.store
commands = timing.commands
STUDY = "one_gather_draw"
SPEC = Path("docs/gather-drawings.md")
READERS = ("all", "tied")
ARCHIVES = {
    **timing.ARCHIVES,
    ask.STUDY: "ecc656cb49c01a8193eea8e869b32d90fdd23080ce9ac4e91949b90cf5fa6af7",
    responses.STUDY: "3b3f1f2959c88446d76bd260dacc1c6afbccf930829b0ec73d7dc1110ea9cf81",
}


def adapt(items, sig, reader):
    baseline, control, raw, layout, query, record = items
    if (
        reader not in READERS
        or query["input"][ask.HEIGHT] != sig[ask.HEIGHT]
        or record["input"][ask.STUDY] != sig[ask.STUDY]
        or record["input"][ask.HEIGHT] != sig[ask.HEIGHT]
    ):
        raise ValueError("Unmatched answer")
    plan, obj, orig, _ = timing.inputs(items[:4], sig)
    if plan["stitches"] != obj["stitches"]:
        raise ValueError("Unmatched draft")
    codes = responses.apply(query, plan["operations"], record["value"], reader)
    choice = {"input": control["input"], "rules": {"aligned": codes}}
    return [baseline, choice, raw, layout], orig, codes


def generate(ctx, layer, i, items, sig):
    seen = {}
    outputs = {}
    for reader in READERS:
        args, orig, codes = adapt(items, sig, reader)
        key = timing.compact(codes)
        if key not in seen:
            if codes == orig["rules"]["image"]:
                sol = orig["solutions"]["image"]
                seen[key] = {
                    "same": 1,
                    "changed": 0,
                    "peak_um": 0,
                    "h": {
                        "rules": {"h": codes, "a": codes},
                        "solutions": {"h": sol, "a": sol},
                    },
                }
            else:
                seen[key] = timing.generate(ctx, layer, i, args, sig)
        outputs[reader] = seen[key]
    return {"feedback": outputs}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior_dir,
    trained,
    root,
    paired,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights = [
        digest(p / "done.json") for p in (plain, relations, fit, prior_dir, trained)
    ]
    if weights != read(root / prior.STUDY / "protocol.json")["weights"]:
        raise ValueError("Changed geometry backbone")
    tag = {
        "code": digest(Path(__file__)),
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "fit": digest(root / train.STUDY / "full/done.json"),
        "paired": digest(paired / "paired.json"),
        "weights": weights,
        "modules": [
            digest(Path(m.__file__))
            for m in (
                train,
                train.corner,
                draw,
                commands,
                prior,
                store,
                timing,
                ask,
                responses,
            )
        ],
        "helpers": signature(
            (
                "draw_panel_vectors",
                "predict_stitch_vertex",
                "train_panel_vectors",
                "predict_receiver",
                "free_pair_readout",
                "transfer_typed_links",
            )
        ),
    }
    ctx = prior.model.context(
        features, data, serial, plain, relations, fit, prior_dir, trained, paired
    )
    layers = train.load(root, prior_dir)["coupled"]
    cfg = read(root / draw.STUDY / "protocol.json")
    if (
        cfg["weights"] != weights
        or cfg["fit"] != tag["fit"]
        or cfg["paired"] != tag["paired"]
        or cfg["code"] != digest(Path(draw.__file__))
    ):
        raise ValueError("Generator mismatch")
    for module in (ask, responses):
        if read(root / module.STUDY / "protocol.json")["code"] != digest(
            Path(module.__file__)
        ):
            raise ValueError("Question or response code changed")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(ctx, layers, i, items, sig),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior_dir",
        "trained",
        "root",
        "paired",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
