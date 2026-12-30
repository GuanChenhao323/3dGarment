"""Use the S365 reference-assisted corrections before and after coordinate decoding."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import drawing_assignment_cross as cross
from sewable.gen.stitch_program import compact, expand

prior = cross.past.prior.draw
store = cross.store
vectors = prior.vectors
train = prior.train
SPEC = Path("docs/early-gather-transfer.md")
STUDY = "early_gather_draw"
MENU = cross.screen.prev.STUDY
ARCHIVES = {
    **cross.past.PRED,
    "boundary_energy_plans": prior.ARCHIVES["boundary_energy_plans"],
    MENU: cross.screen.ARCHIVES[MENU],
}


def validate(a, c):
    if len(a) != len(c) or not a or a == c:
        raise ValueError("Expected a changed list")
    for u, v in zip(a, c, strict=True):
        if u != v and (not u or not v or u[:2] != v[:2] or u[0] != "gather"):
            raise ValueError("Not a pure scale correction")


def generate(ctx, layer, i, items, sig):
    parent, free, base, menu = items
    if any(
        menu["input"][k] != sig[k]
        for k in ("boundary_geometry", "boundary_energy_plans")
    ) or any(
        parent["input"][k] != sig[k]
        for k in ("boundary_geometry", "boundary_energy_plans")
    ):
        raise ValueError("Different plans")
    original = parent["entries"]["a"]
    plan = base["plans"]["joint"]
    obj = free["drawing"]["geometry"]
    aligned = free["rules"]["aligned"]
    if original["rules"]["a"] != aligned or plan["stitches"] != obj["stitches"]:
        raise ValueError("Original rule drift")
    if not menu["changed"]:
        return {"changed": 0}
    center = menu["projection"]["rules"]["center"]
    validate(aligned, center)
    rules = {"a": aligned, "c": center, "e": free["rules"]["equal"]}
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
    if compact(da) != compact(original["drawing"]):
        raise ValueError("A reproduction failed")
    yc, dc = render(center)
    nonempty = {"a": aligned, "c": center}
    cache = {"rules": {}, "solutions": {}}

    def entry(y, d, saved):
        return {
            "drawing": d,
            "peak_from_free_um": round(1000 * float((y - y0).abs().sum(1).max())),
            **prior.prior.exe.legacy.transfer(d, saved, nonempty),
        }

    a_entry = entry(ya, da, original)
    if a_entry["solutions"]["a"] != original["solutions"]["a"]:
        raise ValueError("Original projection changed")
    c_entry = entry(yc, dc, a_entry if da == dc else cache)
    return {
        "changed": 1,
        "a": a_entry,
        "c": c_entry,
        "shift_um": round(1000 * float((ya - yc).abs().sum(1).max())),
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
    orig = read(root / prior.STUDY / "protocol.json")
    if (
        orig["code"] != digest(Path(prior.__file__))
        or orig["weights"] != weights
        or orig["fit"] != digest(root / train.STUDY / "full/done.json")
        or orig["paired"] != digest(paired / "paired.json")
        or orig["helpers"] != signature(orig["helpers"])
    ):
        raise ValueError("S349 geometry drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "parent": digest(root / prior.STUDY / "protocol.json"),
        "paired": orig["paired"],
        "weights": weights,
        "modules": [
            digest(Path(k.__file__))
            for k in (store, train, train.corner, prior.prior, prior.prior.exe.legacy)
        ],
    }
    ctx = prior.prior.model.context(
        features, data, serial, plain, relations, fit, prior_dir, trained, paired
    )
    layer = train.load(root, prior_dir)["coupled"]
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(ctx, layer, i, items, sig),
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
