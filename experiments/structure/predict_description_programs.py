"""Generate autonomous plans with paired text, masking and rotated text inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import draw_supervision as store
from experiments.structure import predict_boundary_energy as original
from experiments.structure import predict_height_routing as prior
from experiments.structure import train_description_programs as fit

dec = prior.dec
STUDY = "description_program_plans"
ARMS = (*fit.ARMS, "silent", "shift")
CONTROL = "5d878c101f8c7cab746a31102ed467d59144d8a4bcd55612f57e21e3586ad776"


def load_bank(root, features, data, serial, plain, tower, cells, words, trained):
    path = root / fit.STUDY / "all"
    _, _, cfg = dec.backbone(features, data, serial, plain, "val")
    info = fit.stamp(root, features, tower, cells, cfg)
    record = read(path / "done.json")
    baseline = root / "regional_fit/all"
    m = read(baseline / "done.json")
    if (
        digest(path / "done.json") != trained
        or read(path.parent / "protocol.json") != info
        or record["source"] != digest(path.parent / "protocol.json")
        or record["n"] != 10000
        or any(
            digest(path / (k + ".pt")) != f["hash"] for k, f in record["fits"].items()
        )
        or record["orders"] != cfg["orders"]
        or record["bands"] != read(root / fit.height.STUDY / "all/done.json")["bands"]
        or set(record["fits"]) != set(fit.ARMS)
        or any(
            digest(baseline / (k + ".npy")) != m["state"][k] for k in ("mean", "std")
        )
    ):
        raise ValueError("Training drift")
    state = {
        k: np.load(baseline / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    parent = torch.tensor(m["parent"])
    scores = {}
    t = fit.descriptions(words, cfg, "all", False)
    for k in (*fit.ARMS, "joint"):
        model = (fit.prior.controls.make if k == "joint" else fit.make)(
            m["width"], record["bands"]
        )
        net = dec.restore(
            model, path if k != "joint" else root / original.fit.STUDY / "all", k
        )
        cases = {k: x if k == "joint" else fit.join(x, t)}
        if k == "aligned":
            cases.update(
                silent=fit.join(x, torch.zeros_like(t)),
                shift=fit.join(x, fit.text.rotate(t)),
            )
        for arm, inputs in cases.items():
            z = prior.logits(net, inputs, False)
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite logits")
            scores[arm] = z.numpy(), dec.pool(z, parent, len(m["bank"])).numpy()
    mask = t.abs().sum(1).numpy() > 0
    for k in ("silent", "shift"):
        if not all(
            np.array_equal(a[~mask], b[~mask])
            for a, b in zip(scores[k], scores["aligned"], strict=True)
        ):
            raise ValueError("Mask drift")
    return m, scores, cfg["paired"], mask


@torch.no_grad()
def run(
    features, data, serial, plain, root, tower, cells, words, trained, full, published
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, paired, mask = load_bank(
        root, features, data, serial, plain, tower, cells, words, trained
    )
    previous = read(root / original.STUDY / "protocol.json")
    if (
        previous["paired"] != paired
        or previous["fit"] != digest(root / original.fit.STUDY / "all/done.json")
        or previous["code"] != digest(Path(original.__file__))
    ):
        raise ValueError("Joint fit drift")
    raw, merged = scores.pop("joint")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    decoder = dec.Decoder(keys, vocab)
    search = dec.Search(keys, vocab)
    tag = {
        "code": digest(Path(__file__)),
        "fit": trained,
        "archives": {original.STUDY: CONTROL},
        "spec": digest(fit.SPEC),
        "paired": paired,
        "modules": [
            digest(Path(m.__file__)) for m in (store, prior, dec, fit, original)
        ],
        "helpers": dec.signature(
            (
                "plan_typed_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "train_typed_links",
                "read_bundle_roles",
            )
        ),
    }

    def generate(i, items, sig):
        generated = prior.predict(i - 1, scores, decoder, search, m["bank"])
        dec.check(
            search, m["bank"], items[0]["plans"]["joint"], raw[i - 1], merged[i - 1]
        )
        if not mask[i - 1] and any(
            generated[k] != generated["aligned"] for k in ("silent", "shift")
        ):
            raise ValueError("Mask changed decoded output")
        return {"plans": generated, "available": bool(mask[i - 1])}

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("words", type=Path)
    p.add_argument("trained")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
