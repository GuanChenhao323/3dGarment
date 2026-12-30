"""Change the timing of the count reader, independently of projection policy."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_corner_requests as draw
from experiments.structure import execute_command_counts as commands
from sewable.gen.stitch_program import compact, expand

prior = draw.prior
vectors = draw.vectors
train = draw.train
store = draw.store
STUDY = "count_conditioned_draw"
SPEC = Path("docs/count-conditioned-drawings.md")
ARCHIVES = {
    draw.STUDY: "cecc8831618358226f25a155282b5792ca4347045bb835f897cb9e4bf1a2d453",
    commands.STUDY: "a4fd6ca86609126058dcb71f982abc118c5d6cd534952a342fcec2f57d0bb88d",
    **draw.ARCHIVES,
}


def entry(row, arm):
    return row["drawings"][row["owners"][arm]]


def inputs(items, sig):
    baseline, choices, data, source_plan = items
    if any(r["input"][k] != sig[k] for k in draw.ARCHIVES for r in (baseline, choices)):
        raise ValueError("Different addresses")
    plan, source = commands.source([source_plan, data], sig)
    orig = entry(baseline, "coupled_image")
    if (
        orig["rules"]["image"] != plan["operations"]
        or entry(baseline, "free_image")["drawing"] != source["drawing"]
    ):
        raise ValueError("Original command drift")
    return plan, source["drawing"]["geometry"], orig, choices["rules"]["aligned"]


def generate(ctx, layer, i, items, sig):
    plan, obj, orig, aligned = inputs(items, sig)
    rules = {"h": plan["operations"], "a": aligned}
    for codes in rules.values():
        expand(obj, codes)
    tokens = plan["actions"]
    net, x, cls, _, _, _ = ctx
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

    def render(codes):
        y, _, goal, _, after, _ = train.corner.predict(
            layer,
            z,
            edges,
            kind[a],
            controls,
            train.corner.labels(codes),
            top,
            "coupled",
        )
        if not all(t.isfinite().all() for t in (y, goal, after)):
            raise ValueError("Nonfinite output")
        d = vectors.redraw(obj, tokens, kind.tolist(), v[0], mask, (y / 120).asinh())
        if d["status"] == "ok" and d["geometry"]["stitches"] != plan["stitches"]:
            raise ValueError("Changed stitch partners")
        return y, d

    yh, h = render(rules["h"])
    if compact(h) != compact(orig["drawing"]):
        raise ValueError("Coupled drift")
    ya, new = render(aligned) if aligned != rules["h"] else (yh, h)
    same = compact(new) == compact(h)
    hs = prior.exe.legacy.transfer(h, orig, rules)
    if hs["solutions"]["h"] != orig["solutions"]["image"]:
        raise ValueError("Original solution lost")
    record = {
        "same": int(same),
        "changed": int(aligned != rules["h"]),
        "peak_um": round(1000 * float((yh - ya).abs().sum(1).max())),
        "h": hs,
    }
    if not same:
        record["a"] = {
            "drawing": new,
            **prior.exe.legacy.transfer(new, {"rules": {}, "solutions": {}}, rules),
        }
    return record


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
            for m in (train, train.corner, draw, commands, prior, store)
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
