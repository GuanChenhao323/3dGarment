"""Blind transfer of a frozen axis fit to Global and Height plans."""

import argparse
from pathlib import Path

import predict_bundle_axis as axis
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import predict_branch_supervision as pred

STUDY = "branch_axis_draw"
SPEC = Path("docs/branch-axis-transfer.md")
ARCHIVES = {
    pred.STUDY: "4f3cfa470636887089a2bf46d1340d3a0f4b53e3ddbba073099aef3c921c2fb4",
    pred.base.STUDY: pred.HEIGHT,
}
ARMS = ("own", "fixed", "height")


def plans(gen, base):
    height = base["plans"]["height"]
    return {
        "own": gen["plans"]["global"],
        "fixed": {**height, "operations": gen["fixed"]["global"]},
        "height": height,
    }


def generate(i, items, sig, x, m, weights):
    if items[0]["input"][pred.base.STUDY] != sig[pred.base.STUDY]:
        raise ValueError("Different images")
    output = {}
    for arm, v in plans(*items).items():
        out = axis.predict(v, m, weights, x[i - 1], x[i % 500])
        for code in out["codes"].values():
            if any(
                (a == 0) != (b == 0) or (a and a[:2] != b[:2])
                for a, b in zip(v["operations"], code, strict=True)
            ):
                raise ValueError("Changed type or side")
        output[arm] = out
    return {"results": output}


def run(features, data, serial, plain, root, full, published):
    _, _, _, _, cfg, x = axis.hidden(features, data, serial, plain, root, "val")
    m = root / "regional_fit/all/done.json"
    if (
        digest(m) != pred.dec.FIT
        or cfg["paired"] != read(root / pred.STUDY / "protocol.json")["paired"]
        or len(x) != 500
    ):
        raise ValueError("Changed cohort")
    weights = axis.load_fit(root, data, cfg)
    tag = {
        "archives": ARCHIVES,
        "axis": digest(root / "axis_fit/full.json"),
        "fit": pred.dec.FIT,
        "paired": cfg["paired"],
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "helpers": signature(
            (
                "fit_bundle_axis",
                "predict_bundle_axis",
                "fit_edge_budgets",
                "read_bundle_roles",
                "train_pair_readout",
            )
        ),
    }
    meta = read(m)
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(i, items, sig, x, meta, weights),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
