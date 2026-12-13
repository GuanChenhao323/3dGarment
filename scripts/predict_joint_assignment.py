"""Reassign generated opening and closing positions, without reading validation targets."""

import argparse
from pathlib import Path

import torch
from beam_prefix import archive
from direct_gather_mode import finish
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_joint_assignment import (
    MODES,
    Assignment,
    assign,
    batch,
    inputs,
    sources,
    strip,
)
from train_pair_readout import backbone

PLANS = ("prefix", "mean")


def load(features, data, serial, plain, fit, first):
    _, x, cfg = backbone(features, data, serial, plain, "val")
    meta = read(fit / "protocol.json")
    done = read(fit / "done.json")
    if (
        len(x) != 500
        or meta["source"] != digest(plain / "done.json")
        or meta["paired"] != cfg["paired"]
        or meta["helpers"] != sources()
        or done["source"] != digest(fit / "protocol.json")
        or set(done["files"]) != set(MODES)
        or (meta["small"] and not first)
        or (not meta["small"] and meta["orders"] != cfg["orders"])
    ):
        raise ValueError("Wrong split or assignment models")
    models = {}
    for m in MODES:
        mark = fit / (m + ".json")
        detail = read(mark)
        file = fit / (m + ".pt")
        if (
            done["files"][m] != digest(mark)
            or detail["weights"] != digest(file)
            or detail["mode"] != m
            or detail["source"] != done["source"]
            or len(detail["history"]) != len(meta["orders"])
        ):
            raise ValueError("Wrong assignment checkpoint")
        net = Assignment(x.size(1))
        net.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
        models[m] = net.eval()
    return models, x, cfg


def select(item):
    j = item["picks"]["mean"]
    return {
        "prefix": item["one"][0]["actions"] if item["one"] else None,
        "mean": item["beam"][j]["actions"] if j is not None else None,
    }


@torch.no_grad()
def infer(models, x, plans):
    if len(x) != len(plans) or set(models) != set(MODES):
        raise ValueError("Mismatched models or images")
    results = [dict.fromkeys(MODES) for _ in plans]
    active = [i for i, p in enumerate(plans) if p is not None]
    if not active:
        return results
    erased = [strip(plans[i]) for i in active]
    args = batch([inputs(v) for v in erased], "cpu")
    for m, model in models.items():
        if model.training:
            raise ValueError("Expected evaluation mode")
        logits = model(x[active], *args, m)
        for i, t, z in zip(active, erased, logits, strict=True):
            proposal = assign(t, z)
            if strip(proposal) != t:
                raise ValueError("Changed positions")
            results[i][m] = proposal
    return results


def helpers():
    return signature(
        (
            "predict_joint_assignment",
            "train_joint_assignment",
            "beam_prefix",
            "train_pair_readout",
        )
    )


def run(features, data, serial, plain, fit, beam, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    models, x, cfg = load(features, data, serial, plain, fit, first)
    meta, paths = archive(beam, part)
    if cfg["paired"] != meta["paired"] or not out.resolve().is_relative_to(
        Path.home().resolve()
    ):
        raise ValueError("Wrong inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "paired": cfg["paired"],
            "fit": digest(fit / "done.json"),
            "beam": digest(beam / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "beam": digest(beam / part / "done.json")},
    )
    files = {}
    for start in range(0, len(paths), 8):
        original = [select(item) for item in paths[start : start + 8]]
        result = {
            k: infer(models, x[start : start + 8], [t[k] for t in original])
            for k in PLANS
        }
        for j, v in enumerate(original):
            i = start + j + 1
            f = out / f"case_{i:03d}.json"
            row = {k: {"original": v[k], **result[k][j]} for k in PLANS}
            if v["prefix"] == v["mean"] and row["prefix"] != row["mean"]:
                raise ValueError("Same plans should reproduce")
            record_json(f, {"rank": i, "source": stamp, **row})
            files[f.name] = digest(f)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "beam", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
