"""Cross modal and image-conditioned instructions at drawing and execution."""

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

STUDY = "joint_command_draw"
SPEC = Path("docs/joint-command-drawings.md")
ARCHIVES = {
    "boundary_geometry": "c9ef49ca4d9d9843587039430f9128fdea83f981bd6e675f2099159a2cdd7c03",
    "boundary_energy_plans": "5d878c101f8c7cab746a31102ed467d59144d8a4bcd55612f57e21e3586ad776",
    "count_conditioned_draw": "7d4883e9a3fcd9cc07b747f3c99c553eb01f9dc455ae77fe6cba747d69127e03",
    draw.STUDY: "cecc8831618358226f25a155282b5792ca4347045bb835f897cb9e4bf1a2d453",
}


def inputs(items, sig):
    free, source, hist, corners = items
    if (
        free["input"]["boundary_energy_plans"] != sig["boundary_energy_plans"]
        or hist["input"][draw.STUDY] != sig[draw.STUDY]
        or any(free["input"][k] != corners["input"][k] for k in draw.ARCHIVES)
    ):
        raise ValueError("Different input image")
    plan = source["plans"]["joint"]
    obj = free["drawing"]["geometry"]
    rules = {
        k: free["rules"][v]
        for k, v in (("a", "aligned"), ("m", "mode"), ("e", "equal"))
    }
    if (
        plan["stitches"] != obj["stitches"]
        or plan["mode"] != rules["m"]
        or any(rules["e"])
    ):
        raise ValueError("Plan mismatch")
    return plan, obj, rules


def cached(d, hist, corners):
    seen = {"rules": {}, "solutions": {}}
    if d["status"] != "ok":
        return seen
    key = compact(d)

    def add(v):
        for k, codes in v["rules"].items():
            j = str(len(seen["rules"]))
            seen["rules"][j] = codes
            seen["solutions"][j] = v["solutions"][k]

    for tag in ("coupled_image", "coupled_mode", "coupled_equal"):
        v = corners["drawings"][corners["owners"][tag]]
        if compact(v["drawing"]) == key:
            add(v)
            if tag == "coupled_image":
                add(hist["h"])
    if not hist["same"] and compact(hist["a"]["drawing"]) == key:
        add(hist["a"])
    return seen


def generate(ctx, layer, i, items, sig):
    plan, obj, rules = inputs(items, sig)
    free, _, hist, corners = items
    for codes in rules.values():
        expand(obj, codes)
    tokens = plan["actions"]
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

    y0, *_ = train.corner.predict(
        vec["free"],
        z,
        edges,
        kind[a],
        controls,
        train.corner.labels(rules["e"]),
        top,
        "free",
    )
    if compact(
        vectors.redraw(obj, tokens, kind.tolist(), v[0], mask, (y0 / 120).asinh())
    ) != compact(free["drawing"]):
        raise ValueError("Free coordinates changed")
    ya, da = render(rules["a"])
    ym, dm = render(rules["m"]) if rules["a"] != rules["m"] else (ya, da)
    same = compact(da) == compact(dm)
    records = {}
    for name, y, d in (("a", ya, da), ("m", ym, dm)):
        if name == "m" and same:
            continue
        commands_here = rules if name == "a" else {k: rules[k] for k in ("a", "m")}
        z0 = prior.exe.legacy.transfer(d, cached(d, hist, corners), commands_here)
        records[name] = {
            "drawing": d,
            "peak_from_free_um": round(1000 * float((y - y0).abs().sum(1).max())),
            **z0,
        }
    return {
        "same": int(same),
        "changed": int(rules["a"] != rules["m"]),
        "peak_um": round(1000 * float((ya - ym).abs().sum(1).max())),
        "entries": records,
    }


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
