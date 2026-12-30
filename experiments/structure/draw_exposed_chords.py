"""Run two frozen pre-closure chord adaptations on the same 500 autonomous plans."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import command_error_classes as base
from experiments.structure import train_exposed_chords as fit
from sewable.gen.stitch_program import compact, expand

draw = fit.draw
store = draw.store
STUDY = "exposed_chord_draw"
ARCHIVES = {k: base.ARCHIVES[k] for k in (base.DRAW, base.RAW, base.PLAN)}


def adapt(d, edges, z, w, args, rule):
    xy, kind, a, c, top, *_ = args
    v = d.clone()
    v[edges[:, 0]] += fit.correction(z, w).to(v.dtype)
    size = fit.corner.lengths(v[edges[:, 0]], kind[a], c).view(-1, 2)
    goal = fit.corner.allocate(size, rule)
    return fit.corner.base.construct(v, xy, edges, kind[a], c, goal, top)


def generate(ctx, layer, weights, i, items, sig):
    old, free, source = items
    entry = old["entries"]["a"]
    plan = source["plans"]["joint"]
    obj = free["drawing"]["geometry"]
    codes = free["rules"]["aligned"]
    if (
        plan["stitches"] != obj["stitches"]
        or codes != entry["rules"]["a"]
        or any(old["input"][k] != sig[k] for k in (base.RAW, base.PLAN))
    ):
        raise ValueError("Changed token stream")
    expand(obj, codes)
    net, x, cls, *_ = ctx
    rule = fit.corner.labels(codes)
    z, d, edges, y, args = fit.context(
        net, x[i - 1 : i], cls, plan["actions"], rule, layer
    )
    _, kind, _, _, _, mask, v = args

    def render(q):
        if not q.isfinite().all():
            return {"status": "nonfinite"}
        r = fit.vec.redraw(
            obj, plan["actions"], kind.tolist(), v, mask, (q / 120).asinh()
        )
        if r["status"] == "ok" and r["geometry"]["stitches"] != plan["stitches"]:
            raise ValueError("Partner drift")
        return r

    if compact(render(y)) != compact(entry["drawing"]):
        raise ValueError("Original A changed")
    # Reconstruct the Free drawing for S349 movement accounting.
    _, kind, a, c, top, *_ = args
    h, k, out = fit.vec.encode(
        net,
        x[i - 1 : i],
        fit.vec.trajectory(plan["actions"])[None],
        torch.tensor([len(plan["actions"])]),
    )
    sides = fit.vec.states(h[0], k[0], out[0], plan["actions"], cls)[0]
    u = fit.vec.combine(*sides, "paired")
    y0 = fit.corner.predict(
        ctx[4]["free"],
        u,
        edges,
        kind[a],
        c,
        fit.corner.labels(free["rules"]["equal"]),
        top,
        "free",
    )[0]
    if compact(render(y0)) != compact(free["drawing"]):
        raise ValueError("Free changed")
    result = {}
    for arm, w in weights.items():
        q = adapt(d, edges, z, w, args, rule)
        drawing = render(q)
        moved = (
            round(1000 * float((q - y0).abs().sum(1).max()))
            if drawing["status"] == "ok"
            else 0
        )
        record = draw.prior.exe.legacy.transfer(
            drawing, {"rules": {}, "solutions": {}}, {"a": codes}
        )
        result[arm] = {"drawing": drawing, "peak_from_free_um": moved, **record}
    return {"entries": result}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    receiver,
    prior,
    trained,
    root,
    paired,
    receipt,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights = fit.load(root, plain, relations, prior, receipt)
    cfg = read(root / draw.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["weights"]
        != [
            digest(k / "done.json")
            for k in (plain, relations, receiver, prior, trained)
        ]
        or cfg["helpers"] != signature(cfg["helpers"])
    ):
        raise ValueError("Parent drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(fit.SPEC),
        "fit": receipt,
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "parent": digest(root / draw.STUDY / "protocol.json"),
        "modules": [
            digest(Path(m.__file__))
            for m in (fit, fit.corner, draw, store, draw.prior.exe.legacy)
        ],
    }
    ctx = draw.prior.model.context(
        features, data, serial, plain, relations, receiver, prior, trained, paired
    )
    layer = draw.train.load(root, prior)["coupled"]
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(ctx, layer, weights, i, items, sig),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "prior",
        "trained",
        "root",
        "paired",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
