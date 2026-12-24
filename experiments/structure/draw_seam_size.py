"""Seal four image-only norm allocations before reading any development targets."""

import argparse
from pathlib import Path

import draw_cone as engine
import torch

from experiments.structure import draw_chord_frame as frame
from experiments.structure import image_closure as source
from experiments.structure import learn_seam_size as fit

model = source.model
old = source.old
ARCHIVES = source.ARCHIVES
STUDY = "draw_seam_size"
ARMS = ("original", "raw", *fit.MODES)


def allocate_all(before, rules, x, edges, layers):
    z = fit.design(x, edges, before)
    original = engine.targets(before, rules)
    out = {"original": original, "raw": fit.allocate(original, before)}
    for m in fit.MODES:
        est = layers[m](z, before, m)
        out[m] = (
            fit.allocate(original, est)
            if torch.isfinite(est).all() and (est.sum(1) > 0).all()
            else None
        )
    return out


def draw(net, image, t, raw, layers):
    item = raw["drawings"][raw["owners"]["joint"]]
    selected = item["entries"]["separate"]
    draft = item["free"]
    rules = selected["rules"]
    h, k, v = engine.encode(
        net, image, engine.trajectory(t)[None], torch.tensor([len(t)])
    )
    idx, nxt, _, _, _, mask = engine.links(t)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    x = torch.cat((h[0], v[0, :, :2]), 1)[mask]
    if x.shape[1] != 98 or len(idx) != len(rules):
        raise ValueError("Head inputs")
    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    start = torch.tensor(draft["start"])
    vectors = torch.tensor(draft["vectors"])
    before = torch.tensor(draft["before"])
    top = engine.topology(engine.sizes(t), edges, len(start))

    def build(goal):
        xy = engine.construct(vectors, start, edges, kind[a], controls, goal, top)
        if not torch.isfinite(xy).all():
            return {"status": "invalid_coordinates"}
        return engine.redraw(
            draft["drawing"]["geometry"],
            t,
            kind.tolist(),
            v[0],
            mask,
            (xy / 120).asinh(),
        )

    if build(before) != draft["drawing"]:
        raise ValueError("Free changed")
    entries = {}
    for m, goal in allocate_all(before, rules, x, edges, layers).items():
        if goal is None:
            entries[m] = {"drawing": {"status": "invalid_size"}, "goal": None}
            continue
        d = build(goal)
        if m == "original" and d != selected["drawing"]:
            raise ValueError("Original changed")
        frame.unchanged(draft["drawing"], d)
        entries[m] = {"goal": goal.tolist(), "drawing": d}
    return {"entries": entries, "rules": rules}


@torch.no_grad()
def run(features, data, serial, plain, prior, root, paired, published):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = engine.backbone(features, data, serial, plain, "val")
    if len(x) != 500 or old.digest(paired / "paired.json") != cfg["paired"]:
        raise ValueError("Changed image set")
    layers = fit.load(root, prior)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(fit.SPEC),
        "archives": ARCHIVES,
        "plain": old.digest(plain / "done.json"),
        "paired": cfg["paired"],
        "fit": old.digest(root / fit.STUDY / "full/done.json"),
        "modules": [
            old.digest(Path(m.__file__)) for m in (model, old, fit, source, frame)
        ],
        "helpers": model.signature(
            (
                "draw_cone",
                "train_panel_vectors",
                "train_closed_lengths",
                "predict_stitch_vertex",
                "train_pair_readout",
                "train_stitch_vertex",
                "draw_closed_lengths",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Drawing protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            plans, raw = [old.checked(p, idx, i) for p, idx in arc]
            if raw["input"] != sig[0]:
                raise ValueError("Wrong plan")
            z = draw(net, x[i - 1 : i], plans["plans"]["joint"]["actions"], raw, layers)
            rows.append({"rank": i, "input": sig, **z})
            if i % 50 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "serial", "plain", "prior", "root", "paired"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
