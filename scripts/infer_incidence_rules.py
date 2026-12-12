"""Attach directed rules to generated graph and panels using frozen visual estimators."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_visible_repairs import pair
from fit_visual_mates import SEEDS, Model, pack
from infer_visual_archive import context, operation
from mate_image_features import load, parts
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output

from sewable.gen.stitch_program import compact

ARMS = ("visual_geometry", "visual_program")


def bound_ops(obj, ops):
    lookup = {pair(*op[1:3]): op for op in ops}
    if len(lookup) != len(ops) or len(ops) != len(obj["stitches"]):
        raise ValueError("Wrong number of rules")
    codes = []
    for a, b, _ in obj["stitches"]:
        op = lookup[pair(a, b)]
        codes.append(
            0
            if op[0] == "seam_equal"
            else [op[0], int(tuple(op[1]) == tuple(b)), op[3]]
        )
    return codes


def run(features, fit, graphs, contours, visual, out, pilot):
    torch.set_num_threads(1)
    cfg = read(fit / "protocol.json")
    meta = read(contours / "protocol.json")
    plan = read(graphs / "protocol.json")
    blocks = [
        digest(p.with_suffix(".json"))
        for s, n in (("train", 128 if pilot else 10000), ("val", 128 if pilot else 500))
        for _, p in parts(features, s, n)
    ]
    if (
        cfg["pilot"] != pilot
        or cfg["blocks"] != blocks
        or plan["fit"] != digest(fit / "protocol.json")
        or meta["graphs"] != digest(graphs / "protocol.json")
        or meta["predictions"] != digest(contours / "predictions.json")
    ):
        raise ValueError("Mismatched conditions")
    source = read(contours / "predictions.json")
    train, val = [torch.from_numpy(load(features, s, pilot)) for s in ("train", "val")]
    images = ((val - train.mean(0)) / train.std(0).clamp_min(0.01)).clamp(-5, 5)
    if [x["rank"] for x in source] != list(range(1, len(images) + 1)):
        raise ValueError("Bad cohort")
    cases = []
    for r in source:
        if r["status"] == "ok":
            p, _, _ = parse_output(compact(r["geometry"]), "geometry")
            cases.append(context(p))
        else:
            cases.append(([], []))
    weights = {}
    ensemble = {m: [] for m in ARMS}
    with torch.no_grad():
        for seed in SEEDS[:1] if pilot else SEEDS:
            root = visual / ("pilot" if pilot else str(seed))
            info = read(root / "protocol.json")
            if (
                info["pairs"] != cfg["paired"]
                or info["seed"] != seed
                or info["features"] != blocks
                or info["code"]
                != digest(Path(__file__).with_name("fit_visual_mates.py"))
            ):
                raise ValueError("Incorrect visual model")
            vocab = {tuple(k): j + 1 for j, k in enumerate(info["vocab"])}
            x, offsets, _ = pack(
                [(i, [(v, None) for v in obs]) for i, (obs, _) in enumerate(cases)],
                vocab,
                False,
            )
            for arm in ARMS:
                path = root / arm / "final.pt"
                done = read(path.with_name("done.json"))
                if (
                    done["digest"]["final.pt"] != digest(path)
                    or done["seed"] != seed
                    or done["view"] + "_" + done["arm"] != arm
                ):
                    raise ValueError("Weights changed")
                weights[f"{seed}/{arm}"] = digest(path)
                model = Model(len(vocab))
                model.load_state_dict(
                    torch.load(path, map_location="cpu", weights_only=True)
                )
                model.eval()
                ensemble[arm].append(torch.stack(model(images, *x)))
    pred = {m: torch.stack(v).mean(0).numpy() for m, v in ensemble.items()}
    if not all(np.isfinite(v).all() for v in pred.values()):
        raise ValueError("Nonfinite outputs")
    outputs = []
    for i, (r, (obs, defaults)) in enumerate(zip(source, cases, strict=True)):
        row = {"rank": i + 1, "status": r["status"]}
        if r["status"] == "ok":
            for m in ARMS:
                ops = defaults + [
                    operation(v, pred[m][:, j])
                    for j, v in enumerate(obs, int(offsets[i]))
                ]
                row[m] = bound_ops(r["geometry"], ops)
        outputs.append(row)
    out.mkdir(exist_ok=False, parents=True)
    record_json(out / "rules.json", outputs)
    record_json(
        out / "protocol.json",
        {
            "pilot": pilot,
            "code": digest(Path(__file__)),
            "weights": weights,
            "drawing": digest(contours / "protocol.json"),
            "rules": digest(out / "rules.json"),
        },
    )
    print(
        len(source),
        "designs",
        sum(len(v) for v, _ in cases),
        "cross",
        sum(len(v) for _, v in cases),
        "self",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "fit", "graphs", "contours", "visual", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
