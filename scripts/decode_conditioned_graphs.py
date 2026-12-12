"""Standalone graph replay from training incidence and validation image scores only."""

import argparse
from pathlib import Path

import numpy as np
from condition_image_pairs import WEIGHT, Conditional, predict
from decode_image_incidence import Decoder
from predict_stitch_program import digest, read, record_json


def run(fit, original, out):
    meta = read(fit / "protocol.json")
    base = read(original / "protocol.json")
    if (
        meta["pilot"]
        or base["pilot"]
        or base["fit"] != digest(fit / "protocol.json")
        or base["graphs"] != digest(original / "graphs.json")
        or any(
            meta["files"][k] != digest(fit / k) for k in ("inventory.npy", "prob.npy")
        )
    ):
        raise ValueError("Changed input")
    model = Conditional(
        Decoder(meta["vocabulary"]), np.load(fit / "inventory.npy", allow_pickle=False)
    )
    proposals = read(original / "graphs.json")
    scores = np.load(fit / "prob.npy", allow_pickle=False)
    if len(proposals) != len(scores) or len(scores) != 500:
        raise ValueError("Incomplete image predictions")
    out.mkdir(exist_ok=True, parents=True)
    graphs = []
    for i, (r, s) in enumerate(zip(proposals, scores, strict=True), 1):
        if r["rank"] != i:
            raise ValueError("Wrong rank")
        graphs.append({**r, "joint": predict(model, r["joint"], s)})
        if i % 100 == 0:
            print(i, flush=True)
    record_json(out / "graphs.json", graphs)
    record_json(
        out / "protocol.json",
        {
            "fit": base["fit"],
            "graphs": digest(out / "graphs.json"),
            "pilot": False,
            "original": digest(original / "protocol.json"),
            "code": digest(Path(__file__)),
            "weight": WEIGHT,
            "sources": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "condition_image_pairs",
                    "diagnose_image_inventory",
                    "decode_image_incidence",
                )
            },
        },
    )
    print(
        "changed",
        sum(x["joint"] != y["joint"] for x, y in zip(graphs, proposals, strict=True)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "original", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
