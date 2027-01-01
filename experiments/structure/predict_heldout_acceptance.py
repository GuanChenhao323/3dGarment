"""Select a frozen Whole proposal using evidence available at inference."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import fit_heldout_acceptance as train

STUDY = "predict_heldout_acceptance"
DRAW = "12f18c0e667ee0872ba0f01a9b8a76f478c7f4e5de14335208ac8721963cd490"
draw = train.draw
pred = draw.pred
base = pred.pred.base
scoring = train.scoring


def choose(s, m, r, z, forecast, initial, sig, models):
    if forecast["input"][base.STUDY] != sig[base.STUDY]:
        raise ValueError("Unpaired plan")
    plan = initial["plans"]["height"]
    rows = scoring.features(s, m["bank"], plan, forecast, r, z)
    return {
        "rows": rows,
        "decisions": {
            k: scoring.decision(rows, k, models[k]) for k in scoring.POLICIES
        },
    }


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, receipt, full, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pred.store.old.private(root)
    path = root / train.STUDY
    metadata = read(path / "protocol.json")
    record = read(path / "all/done.json")
    m, scores, h = base.load_bank(
        root, features, data, serial, plain, tower, cells, pred.pred.FIT
    )
    if not (
        h == digest(paired / "paired.json") == metadata["paired"]
        and record["source"] == digest(path / "protocol.json")
        and digest(path / "all/done.json") == receipt
        and digest(path / "all/outcomes.json") == record["outcomes"]
        and record["stats"]["n"] == 2000
        and metadata["spec"] == digest(train.SPEC)
        and metadata["code"] == digest(Path(train.__file__))
        and metadata["features"] == digest(Path(scoring.__file__))
        and record["receipt"] == digest(root / draw.STUDY / "all/done.json")
    ):
        raise ValueError("Wrong fitted selector")
    tag = {
        "code": digest(Path(__file__)),
        "spec": metadata["spec"],
        "training": receipt,
        "fit": pred.pred.FIT,
        "paired": h,
        "archives": {pred.STUDY: DRAW, base.STUDY: pred.pred.CONTROL},
        "modules": [
            digest(Path(v.__file__))
            for v in (train, scoring, draw, pred, pred.dec, pred.store, base)
        ],
        "helpers": signature(
            (
                "decode_regional_programs",
                "propose_bundle_graphs",
                "boundary_bundles",
                "plan_typed_links",
                "train_typed_links",
                "train_regional_programs",
            )
        ),
    }
    s = draw.search(m)
    raw, z = scores["height"]

    def process(i, items, sig):
        return choose(s, m, raw[i - 1], z[i - 1], *items, sig, record["models"])

    pred.store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
