"""One prediction per image from the two matched panel loss fits."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import draw_supervision as store
from experiments.structure import fit_panel_tail as fit
from experiments.structure import predict_height_routing as base

STUDY = "panel_tail_draw"
HEIGHT = "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab"
ARMS = ("height", *fit.ARMS)
dec = base.dec


def check(root, m, parent, inputs, arm, receipt):
    folder = root / (fit.STUDY + "_" + arm)
    src = folder / "protocol.json"
    meta = read(src)
    path = folder / "all"
    info = read(path / "done.json")
    if not (
        receipt == digest(path / "done.json")
        and info["source"] == digest(src)
        and meta["inputs"] == inputs
        and meta["arm"] == arm == info["arm"]
        and meta["code"] == digest(Path(fit.__file__))
        and meta["spec"] == digest(fit.SPEC)
        and meta["height"] == digest(Path(fit.height.__file__))
        and meta["inventory"] == digest(Path(fit.prior.__file__))
        and meta["models"] == fit.HIST
        and info["n"] == 10000
        and len(info["loss"]) == 18
        and np.isfinite(info["loss"]).all()
        and info["parameters"] == parent["parameters"]
        and info["initial"] == parent["fits"]["height"]["initial"]
        and info["checkpoint"] == digest(path / "panel.pt")
    ):
        raise ValueError("Training drift")
    torch.manual_seed(fit.reg.SEED)
    model = fit.height.network(m["width"], parent["bands"], "height")
    model.load_state_dict(
        torch.load(path / "panel.pt", map_location="cpu", weights_only=True)
    )
    if fit.reg.parameters(model) != info["final"]:
        raise ValueError("Weights differ")
    return model.eval(), info["assignment"]


def verify_base(search, bank, raw, merged, plan):
    dec.check(search, bank, plan, raw, merged)
    if "actions" not in plan:
        raise ValueError("Historical rejection")
    chosen = search.offsets[:-1] + np.asarray(plan["picks"])
    return float(search.costs(merged)[0][chosen].sum())


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    root,
    tower,
    cells,
    incident,
    permuted,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = fit.reg.backbone(features, data, serial, plain, "val")
    m, parent = fit.inventory(root, "all")
    inputs = fit.height.stamp(root, features, tower, cells, cfg)
    if read(root / "height_fit/protocol.json") != inputs:
        raise ValueError("Wrong inputs")
    state = {
        k: np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False)
        for k in ("mean", "std")
    }
    if any(
        digest(root / "regional_fit/all" / (k + ".npy")) != parent["state"][k]
        for k in state
    ):
        raise ValueError("Normalization drift")
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    parent_ids = torch.tensor(m["parent"])
    models = {}
    counts = []
    for k, r in zip(fit.ARMS, (incident, permuted), strict=True):
        model, c = check(root, m, parent, inputs, k, r)
        models[k] = model
        counts.append(c)
    if counts[0] != counts[1]:
        raise ValueError("Different training exposure")
    torch.manual_seed(fit.reg.SEED)
    models["height"] = dec.restore(
        fit.height.network(m["width"], parent["bands"], "height"),
        root / "height_fit/all",
        "height",
    )
    scores = {}
    for k, model in models.items():
        z = base.logits(model, x, False)
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite logits")
        scores[k] = (z.numpy(), dec.pool(z, parent_ids, len(m["bank"])).numpy())
    old = scores.pop("height")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = dec.Search(keys, vocab)
    decoder = dec.Decoder(keys, vocab)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(fit.SPEC),
        "archives": {"height_draw": HEIGHT},
        "base": digest(Path(base.__file__)),
        "training": digest(Path(fit.__file__)),
        "paired": cfg["paired"],
        "incident": incident,
        "permuted": permuted,
        "helpers": dec.signature(
            (
                "decode_regional_programs",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "plan_typed_links",
                "train_typed_links",
            )
        ),
    }

    def process(i, items, sig):
        prior = items[0]["plans"]["height"]
        verify_base(search, m["bank"], old[0][i - 1], old[1][i - 1], prior)
        plans = base.predict(i - 1, scores, decoder, search, m["bank"])
        return {"plans": {"height": prior, **plans}}

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        if k != "paired":
            cli.add_argument(k, type=Path)
    for k in fit.ARMS:
        cli.add_argument(k)
    for k in ("--full", "--published"):
        cli.add_argument(k, action="store_true")
    run(**vars(cli.parse_args()))
