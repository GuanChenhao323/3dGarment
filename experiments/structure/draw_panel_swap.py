"""Generate two independent shape corrections before reading any validation references."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import novel_realization as source
from experiments.structure import train_panel_swap as train
from sewable.gen.stitch_program import compact, expand

SPEC = train.SPEC
STUDY = "panel_swap_draw"
ARCHIVES = {
    "corner_draw": "cecc8831618358226f25a155282b5792ca4347045bb835f897cb9e4bf1a2d453",
    "height_draw": "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab",
}
vectors = source.vectors
prior = source.prior
store = source.store
audit = source.audit


def render(ctx, frozen, layers, i, tokens, codes, control, key):
    net, x, cls, _, _, _ = ctx
    d = control["drawing"]
    obj = d["geometry"]
    if codes != control["rules"][key]:
        raise ValueError("Different policy")
    expand(obj, codes)
    img = x[i - 1 : i]
    h, k, v = vectors.encode(
        net, img, vectors.trajectory(tokens)[None], torch.tensor([len(tokens)])
    )
    (base, sides), _, mask = vectors.states(h[0], k[0], v[0], tokens, cls)
    z = vectors.combine(base, sides, "paired")
    idx, nxt, *_ = vectors.links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    top = vectors.topology(vectors.sizes(tokens), edges, len(z))

    r = train.head.corner.labels(codes)
    params = (edges, kind[a], controls, r, top)
    cached = train.head.frozen(frozen, z, *params)

    def redraw(y):
        return vectors.redraw(obj, tokens, kind.tolist(), v[0], mask, (y / 120).asinh())

    if compact(redraw(cached[1][0])) != compact(d):
        raise ValueError("Changed control coordinates")
    results = {}
    for name in train.MODES:
        out = layers[name](cached, *params, "neighbor")
        if not all(v.isfinite().all() for v in out):
            raise ValueError("Invalid prediction")
        y = out[0]
        drawing = redraw(y)
        row = {
            "drawing": drawing,
            "peak_from_coupled_um": round(
                1000 * float((y - cached[1][0]).abs().sum(1).max())
            ),
        }
        if drawing["status"] == "ok" and audit.structure(
            drawing["geometry"]
        ) != audit.structure(obj):
            raise ValueError("Topology drift")
        results[name] = row
    return results


def entry(batch, name):
    return batch["drawings"][batch["owners"][name]]


def generate(ctx, frozen, layers, i, items, sig):
    prev, plans = items
    plan = plans["plans"]["height"]
    auto = entry(prev, "coupled_image")
    if (
        prev["input"]["height_draw"] != sig["height_draw"]
        or auto["drawing"]["geometry"]["stitches"] != plan["stitches"]
    ):
        raise ValueError("Changed layout")
    z = render(
        ctx, frozen, layers, i, plan["actions"], plan["operations"], auto, "image"
    )
    return {"drawings": z, "operations": plan["operations"]}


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
        "spec": digest(train.SPEC),
        "fit": digest(root / train.STUDY / "full/done.json"),
        "paired": digest(paired / "paired.json"),
        "weights": weights,
        "modules": [
            digest(Path(m.__file__))
            for m in (train, train.head, train.swap, source, prior)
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
    layers = train.load(root, prior_dir)
    frozen = source.train.load(root, prior_dir)["coupled"]
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(ctx, frozen, layers, i, items, sig),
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
