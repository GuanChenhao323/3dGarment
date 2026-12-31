"""Generate complete legal sewing plans with shared and slotwise decisions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import draw_supervision as store
from experiments.structure import predict_height_routing as prior
from experiments.structure import train_construction_mixture as fit

dec = prior.dec
STUDY = "construction_mixture_plans"
CONTROL = "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab"


def load_bank(root, features, data, serial, plain, tower, cells, trained):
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
    step = fit.loss.initial(m["keys"], m["vocab"], parent)
    for k in fit.ARMS:
        model = fit.loss.extend(
            fit.prior.controls.make(m["width"], record["bands"]), step
        )
        net = dec.restore(model, path, k)
        z = prior.logits(net, x, False)
        logp = fit.loss.distributions(
            z.double(), net.contrast.double(), net.group, len(m["keys"])
        )

        def add(name, raw):
            pooled = dec.pool(raw, parent, len(m["bank"]))
            if not torch.isfinite(pooled).all():
                raise ValueError("Nonfinite mixture")
            scores[name] = (raw.numpy(), pooled.numpy())

        if k != "independent":
            add(k + "_minus", logp[0])
            add(k + "_plus", logp[1])
        if k != "structure":
            add("pooled" if k == "shared" else k, fit.loss.average(logp))
    return m, scores, cfg["paired"]


def legal(search, raw, mass, bank, control=False):
    fine, broad = search.costs(mass)
    ids, reason = search.next_plan(fine, np.empty((0, len(fine))), 0.0)
    if reason:
        return {"failure": reason}
    p = search.unpack(ids, fine, broad)
    v = {
        "actions": p["actions"],
        "picks": p["picks"],
        "mismatch": 0,
        "regret": round(p["fine"], 7),
    }
    v = dec.attach(search, v, bank, raw)
    dec.check(search, bank, v, raw, mass)
    if control:
        ref = search.decode(mass)["joint"]
        if not ref.get("actions") or abs(v["regret"] - ref["regret"]) > 1e-5:
            raise ValueError("Unpruned objective drift")
    return {**v, "score": float(mass[ids].sum())}


def select(a, b):
    if "failure" in a or "failure" in b:
        return {"failure": "incomplete sign optimization"}
    return {
        **(a if a["score"] >= b["score"] else b),
        "plus": int(a["score"] < b["score"]),
    }


def predict(i, scores, search, bank):
    plans = {}
    for k, (z, m) in scores.items():
        v = legal(search, z[i - 1], m[i - 1], bank, i <= 8)
        if k.startswith("structure_") and v.get("actions"):
            v["operations"] = v["mode"]
        plans[k] = v
    for k in ("shared", "structure"):
        plans[k] = select(plans[k + "_minus"], plans[k + "_plus"])
    return {"plans": plans}


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, paired = load_bank(
        root, features, data, serial, plain, tower, cells, trained
    )
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = dec.Search(keys, vocab)
    tag = {
        "code": digest(Path(__file__)),
        "fit": trained,
        "archives": {prior.STUDY: CONTROL},
        "spec": digest(fit.SPEC),
        "paired": paired,
        "modules": [
            digest(Path(m.__file__)) for m in (store, prior, dec, fit, fit.loss)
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
        if items[0]["rank"] != i:
            raise ValueError("Rank drift")
        return predict(i, scores, search, m["bank"])

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
