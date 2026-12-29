"""Generate raw and projected corner-conditioned patterns from sealed Height inputs."""

import argparse
from pathlib import Path

import draw_panel_vectors as vectors
import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import layout_exchange as source
from experiments.structure import train_corner_requests as train
from sewable.gen.stitch_program import compact, expand

store = source.store
prior = store.prior
STUDY = "corner_draw"
ARCHIVES = source.ARCHIVES
# model, drawing instruction, execution instruction
ARMS = {
    "free_image": ("free", "none", "image"),
    "free_mode": ("free", "none", "mode"),
    "free_equal": ("free", "none", "equal"),
    "late_image": ("late", "image", "image"),
    "signal_image": ("signal", "image", "image"),
    "coupled_image": ("coupled", "image", "image"),
    "coupled_mode": ("coupled", "mode", "mode"),
    "coupled_equal": ("coupled", "equal", "equal"),
    "mode_image": ("coupled", "mode", "image"),
}


def requests(plan):
    return {
        "image": plan["operations"],
        "mode": plan["mode"],
        "equal": [0] * len(plan["stitches"]),
    }


def generate(ctx, layers, i, items, sig):
    data, source_plan = items
    entry = source.entry(data)
    plan = source_plan["plans"]["height"]
    d = entry["drawing"]
    obj = d["geometry"]
    tokens = plan["actions"]
    rules = requests(plan)
    for t in rules.values():
        expand(obj, t)
    if (
        data["input"][source.blind.spatial.STUDY] != sig[source.blind.spatial.STUDY]
        or obj["stitches"] != plan["stitches"]
        or rules["image"] != entry["rules"][source.KEY]
        or rules["mode"] != entry["rules"]["height_mode"]
    ):
        raise ValueError("Layout or command drift")
    net, x, cls, _, vec, _ = ctx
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
    drawings = {}
    owners = {}
    requests_by_owner = {}
    seen = {}
    free_xy = None
    for name, (m, cond, policy) in ARMS.items():
        codes = rules[cond] if cond != "none" else rules["equal"]
        key = (m, compact(codes))
        if key not in seen:
            seen[key] = name
            layer = layers[m] if m in train.MODES else vec["free"]
            y, _, goal, before, after, initial = train.corner.predict(
                layer, z, edges, kind[a], controls, train.corner.labels(codes), top, m
            )
            if not all(t.isfinite().all() for t in (y, goal, before, after, initial)):
                raise ValueError("Nonfinite geometry")
            new = vectors.redraw(
                obj, tokens, kind.tolist(), v[0], mask, (y / 120).asinh()
            )
            if m == "free":
                if compact(new) != compact(d):
                    raise ValueError("Free replay")
                free_xy = y
            drawings[name] = {
                "drawing": new,
                "peak_from_free_um": round(
                    1000 * float((y - free_xy).abs().sum(1).max())
                ),
                "goals": goal.tolist(),
                "vectors": before.tolist(),
                "before": initial.tolist(),
                "after": after.tolist(),
            }
            requests_by_owner[name] = {}
        owner = owners[name] = seen[key]
        requests_by_owner[owner][policy] = rules[policy]
    for name, row in drawings.items():
        new = row["drawing"]
        cached = entry if name == "free_image" else {"rules": {}, "solutions": {}}
        solutions = prior.exe.legacy.transfer(new, cached, requests_by_owner[name])
        if name == "free_image" and (
            solutions["computed"]
            or any(
                solutions["solutions"][p] != entry["solutions"][key]
                for p, key in (
                    ("equal", "equal"),
                    ("mode", "height_mode"),
                    ("image", source.KEY),
                )
            )
        ):
            raise ValueError("Lost original solution")
        row.update(solutions)
    return {"owners": owners, "drawings": drawings}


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
            digest(Path(m.__file__)) for m in (train, train.corner, source, prior)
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
