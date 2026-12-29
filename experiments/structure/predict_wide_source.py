"""Image-only extension of the source masks to 64 training rows."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read

from experiments.structure import predict_source_plans as pred
from experiments.structure import source_list_depth as depth
from sewable.gen.stitch_program import compact

base, ctrl, Context, model, dec, store, ORIGINAL = (
    pred.base,
    pred.ctrl,
    pred.Context,
    pred.model,
    pred.dec,
    pred.store,
    pred.ORIGINAL,
)
SPEC = Path("docs/wide-source.md")
STUDY = "wide_source"
ARMS = ("greedy", "top")


def generate(i, ctx, raw, items):
    (old,) = items
    logits = raw[i - 1]
    lists = depth.lists(ctx.matrix, logits, ctx.width)
    plans = {}
    choices = {}
    for k in ARMS:
        ids = lists[k]
        choices[k] = [j + 1 for j in ids]
        if len(ids) != 64 or len(set(ids)) != 64 or choices[k][:4] != old["choices"][k]:
            raise ValueError("Changed list or prefix")
        if i <= 8 and compact(ctx.plan(logits, ids[:4])) != compact(old["plans"][k]):
            raise ValueError("Changed short-list replay")
        plans[k] = ctx.plan(logits, ids)
    return {"choices": choices, "plans": plans, "logits": logits.tolist()}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, h = base.load_bank(
        root, features, data, serial, plain, tower, cells, ctrl.PARENT
    )
    meta = root / "typed_fit/all/done.json"
    if (
        digest(meta) != ORIGINAL
        or h != digest(paired / "paired.json")
        or any(m[k] != read(meta)[k] for k in ("keys", "vocab", "bank", "width"))
    ):
        raise ValueError("Unrecognized source bank")
    bands = read(root / "height_fit/all/done.json")["bands"]
    ctx = Context(model.training(data, paired, m, h, bands), m)
    raw = scores["height"][0].astype(float)
    tag = {
        "archives": {pred.STUDY: depth.DRAWS},
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": ctrl.PARENT,
        "paired": h,
        "bank": ORIGINAL,
        "modules": [
            digest(Path(t.__file__)) for t in (model, base, dec, store, depth, pred)
        ],
        "helpers": dec.signature(
            (
                "plan_typed_links",
                "decode_boundary_bundles",
                "train_typed_links",
                "read_bundle_roles",
                "boundary_bundles",
                "propose_bundle_graphs",
            )
        ),
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(i, ctx, raw, items),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
