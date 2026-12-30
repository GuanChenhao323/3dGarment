"""Select panel masks and whole seam bundles against sewn-edge ranks."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import ordinal_cover as rank
from experiments.structure import predict_boundary_energy as shared

fit = shared.fit
dec = shared.dec
store = shared.store
STUDY = "ordinal_plans"
SPEC = Path("docs/ordinal-cover.md")
ARMS = rank.ARMS
CONTROL = shared.CONTROL
prior = shared.prior


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = dec.backbone(features, data, serial, plain, "train")
    keys, vocab, y, _ = fit.reg.train_rows(data, paired, cfg, 10000)
    baseline = root / "regional_fit/all"
    m = read(baseline / "done.json")
    if fit.reg.compact([keys, vocab]) != fit.reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Changed alphabet")
    info = root / fit.height.STUDY / "all"
    rec = read(info / "done.json")
    if (
        rec["orders"] != cfg["orders"]
        or rec["n"] != 10000
        or any(
            digest(baseline / (k + ".npy")) != m["state"][k] for k in ("mean", "std")
        )
    ):
        raise ValueError("Changed preprocessing")
    state = {
        k: np.load(baseline / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    net = dec.restore(fit.prior.controls.make(m["width"], rec["bands"]), info, "height")
    z = prior.logits(net, x, False)
    raw = z.numpy()
    merged = dec.pool(z, torch.tensor(m["parent"]), len(m["bank"])).numpy()
    decoder = dec.Decoder(keys, vocab)
    search = dec.Search(keys, vocab)
    model = rank.Ordinal(keys, vocab, y.numpy())
    print(model.info, flush=True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "archives": {prior.STUDY: CONTROL},
        "fit": digest(info / "done.json"),
        "dictionary": model.info,
        "modules": [
            digest(Path(v.__file__)) for v in (rank, prior, dec, rank.audit, store)
        ],
        "helpers": dec.signature(
            (
                "boundary_bundles",
                "decode_boundary_bundles",
                "plan_typed_links",
                "train_typed_links",
                "read_bundle_roles",
                "propose_bundle_graphs",
            )
        ),
    }

    def generate(i, items, sig):
        original = prior.predict(
            i - 1, {"height": (raw, merged)}, decoder, search, m["bank"]
        )["height"]
        if fit.reg.compact(original) != fit.reg.compact(items[0]["plans"]["height"]):
            raise ValueError("Height plan drift")
        return {
            "plans": {
                k: model.solve(merged[i - 1], m["bank"], raw[i - 1], k) for k in ARMS
            }
        }

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
