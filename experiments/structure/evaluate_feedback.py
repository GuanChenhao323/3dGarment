"""Score autonomous and supplied layouts separately with the archived coupled control."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import feedback_stats as stats
from experiments.structure import novel_realization as source
from experiments.structure import train_panel_feedback as train
from sewable.gen.stitch_program import compact, expand

SPEC = train.SPEC
STUDY = "panel_feedback"
ARCHIVES = {
    "novel_realization": "bee909ba7101b958e50aac5410d4534a0978009c45591a7e4c2a61e9ed3a5ce6",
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
        out = layers[name](cached, *params, name)
        if not all(v.isfinite().all() for v in out):
            raise ValueError("Invalid prediction")
        y = out[0]
        drawing = redraw(y)
        row = {
            "drawing": drawing,
            "peak_from_free_um": round(
                1000 * float((y - cached[1][0]).abs().sum(1).max())
            ),
        }
        row.update(
            prior.exe.legacy.transfer(
                drawing, {"rules": {}, "solutions": {}}, {key: codes}
            )
        )
        results[name] = row
    return results


def entry(batch, name):
    return batch["drawings"][batch["owners"][name]]


def evaluate(ctx, frozen, layers, i, items, sig, ref):
    hist, prev, plans = items
    if not hist["novel"] and i > 8:
        return {"novel": 0}
    if prev["input"]["height_draw"] != sig["height_draw"]:
        raise ValueError("Misaligned plan")
    plan = plans["plans"]["height"]
    auto = entry(prev, "coupled_image")
    generated = render(
        ctx, frozen, layers, i, plan["actions"], plan["operations"], auto, "image"
    )
    supplied = hist["generated"]
    target = entry(supplied, "coupled_declared")
    commands = supplied["rules"]["declared"]
    stress = render(
        ctx, frozen, layers, i, hist["actions"], commands, target, "declared"
    )
    gt = audit.reference(ref)
    g, t, c = source.supplied(ref)
    if hist["actions"] != t or commands != c:
        raise ValueError("Different diagnostic")
    p = source.parse_output(compact(auto["drawing"]["geometry"]), "geometry")[0]
    exact = source.grade.past.past.prior.levels(
        audit.structure(auto["drawing"]["geometry"]), audit.structure(g)
    )["exact"]
    scores = {
        "autonomous": {"coupled": hist["scores"]["autonomous"]},
        "supplied": {"coupled": hist["scores"]["coupled_declared"]},
    }
    proof = {}
    for m in train.MODES:
        a, proof[m + "_autonomous"] = source.grade.assess(
            generated[m],
            ["coupled_image"],
            {"image": plan["operations"]},
            ref,
            gt,
            exact,
            p,
        )
        scores["autonomous"][m] = a["coupled_image"]
        b, proof[m + "_supplied"] = source.assess(
            stress[m], [m + "_declared"], {"declared": commands}, ref, gt, g
        )
        scores["supplied"][m] = b[m + "_declared"]
    return {
        "novel": hist["novel"],
        "scores": scores,
        "proof": proof,
        "autonomous": generated,
        "supplied": stress,
        "exact": exact,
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
    refs,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prev = read(root / source.STUDY / "protocol.json")
    weights = [
        digest(p / "done.json") for p in (plain, relations, fit, prior_dir, trained)
    ]
    if (
        prev["weights"] != weights
        or prev["code"] != digest(Path(source.__file__))
        or prev["paired"] != digest(paired / "paired.json")
        or prev["refs"] != digest(refs)
    ):
        raise ValueError("Different backend")
    tag = {
        "code": digest(Path(__file__)),
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "fit": digest(root / train.STUDY / "full/done.json"),
        "paired": prev["paired"],
        "refs": prev["refs"],
        "weights": weights,
        "modules": [
            digest(Path(m.__file__))
            for m in (train, train.head, source, source.grade, stats)
        ],
        "helpers": signature(
            (
                "draw_panel_vectors",
                "grade_neutral_joint",
                "run_free_boundary",
                "score_stitch_vertex",
                "predict_stitch_vertex",
                "train_panel_vectors",
                "transfer_typed_links",
            )
        ),
    }
    ctx = prior.model.context(
        features, data, serial, plain, relations, fit, prior_dir, trained, paired
    )
    frozen = source.train.load(root, prior_dir)["coupled"]
    layers = train.load(root, prior_dir)
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(ctx, frozen, layers, i, items, sig, pop[i - 1]),
        stats.tables,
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
        "refs",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
