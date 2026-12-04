"""Run the released StEm-Net design head on the same nine pristine drapes as the material test."""

import argparse
import os
from pathlib import Path

import torch
from localize_sleeve_damage import digest
from run_chunked_validation import select_card
from test_published_single_gather_edits import atomic_table
from test_stemnet_cap_drapes import (
    decode,
    encode_observation,
    model_context,
    predict,
    read,
    weight_digest,
    write_once,
)


def run(a):
    torch.set_num_threads(1)
    device = "cuda" if a.steps else "cpu"
    plan = a.enrollment / "protocol.json"
    previous = read(a.archive / "protocol.json")
    metadata = {
        "weights_md5": weight_digest(a),
        "body": digest(a.body),
        "model_source": digest(a.source / "models.py"),
    }
    if any(previous[k] != x for k, x in metadata.items()):
        raise ValueError("Different archived model")
    splits = read(a.split)
    roster = read(plan)["roster"]
    test = set(splits["test"])
    others = set(splits["validation"]) | set(splits["training"])
    if any(x["gid"].replace("__", "/") not in test - others for x in roster):
        raise ValueError("An enrolled source is outside the official test split")
    if read(a.network / "protocol.json")["enrollment"] != digest(plan):
        raise ValueError("Different registered observations")
    a.out.mkdir(parents=True, exist_ok=True)
    write_once(
        a.out / "protocol.json",
        {
            **metadata,
            "enrollment": digest(plan),
            "split": digest(a.split),
            "device": device,
            "steps": a.steps,
            "optimizer": digest(a.source / "run_tto_delta_on_test_set.py"),
            "encoder": digest(Path(__file__).with_name("test_stemnet_cap_drapes.py")),
            "script": digest(Path(__file__)),
        },
    )
    model, params, normalizer = model_context(a, device=device)
    rows = []
    for n, x in enumerate(roster[:1] if a.first else roster, 1):
        base = read(a.network / f"r{n:03}.json")
        dest = a.out / f"r{n:03}.json"
        if not dest.exists():
            folder = a.data.joinpath(*x["gid"].split("__"))
            mesh = folder / (folder.name + "_sim.ply")
            if digest(mesh) != base["surface"]:
                raise ValueError("Input mesh changed")
            if a.steps:
                stages = predict(model, params, normalizer, mesh, base["seed"], a.steps)
                write_once(
                    dest,
                    {
                        **base,
                        "stemnet": stages["optimized"],
                        "initial": stages["initial"],
                    },
                )
            else:
                with torch.inference_mode():
                    _, latent = encode_observation(
                        model, normalizer, mesh, base["seed"], device=device
                    )
                    result = decode(model, params, latent)
                write_once(dest, {**base, "stemnet": result})
        current = read(dest)
        z = current["stemnet"]
        rows.append(
            {
                "rank": n,
                "split": "test",
                "left_present": int(z["sleeves"][0]),
                "right_present": int(z["sleeves"][1]),
                "left_factor": z["factors"][0],
                "right_factor": z["factors"][1],
            }
        )
    if not a.first:
        atomic_table(a.out / "measurements.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "data",
        "enrollment",
        "network",
        "archive",
        "source",
        "weights",
        "body",
        "split",
        "out",
    ):
        p.add_argument(key, type=lambda s: Path(s).resolve())
    p.add_argument("--first", action="store_true")
    p.add_argument("--steps", choices=(0, 1000), type=int, default=0)
    a = p.parse_args()
    if a.steps:
        with select_card(min_free_gib=16, idle_only=True) as (uid, _):
            os.environ["CUDA_VISIBLE_DEVICES"] = uid
            print(f"Using idle GPU {uid}", flush=True)
            run(a)
    else:
        run(a)
