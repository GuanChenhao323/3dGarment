"""Revise the sewing program on a free draft, then regenerate coordinates before solving."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_count_conditioned as timing
from experiments.structure import project_draft_roles as roles

prior = timing.prior
train = timing.train
draw = timing.draw
store = timing.store
commands = timing.commands
STUDY = "draft_feedback"
SPEC = Path("docs/draft-feedback.md")
READERS = ("graph", "proxy")
ARCHIVES = {**timing.ARCHIVES, roles.pred.STUDY: roles.ARCHIVES[roles.pred.STUDY]}


def adapt(items, sig, reader):
    """Use S324's second program slot for the selected fusion. Never feed count predictions."""
    baseline, control, raw, layout, feedback = items
    if reader not in READERS or feedback["input"] != {
        k: sig[k] for k in commands.INPUTS
    }:
        raise ValueError("Reader source")
    plan, obj, orig, _ = timing.inputs(items[:-1], sig)
    if (
        feedback["commands"]["height"] != plan["operations"]
        or obj["stitches"] != plan["stitches"]
    ):
        raise ValueError("Unmatched draft")
    codes = feedback["commands"]["fused_" + reader]
    if len(codes) != len(plan["stitches"]):
        raise ValueError("Missing requests")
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
                roles.pred,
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
    if read(root / roles.pred.STUDY / "protocol.json")["code"] != digest(
        Path(roles.pred.__file__)
    ):
        raise ValueError("Draft reader revision")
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
