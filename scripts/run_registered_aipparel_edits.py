"""Run the released AIpparel editing entry point serially on the preflighted local inputs."""

import argparse
import json
import os
import random
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from data.datasets.inference_dataset import InferenceDataset
from torch.utils.data import DataLoader


def run(a):
    paths = {
        name: getattr(a, name).resolve() for name in ("assets", "preflight", "out")
    }
    assets, preflight, out = (paths[k] for k in ("assets", "preflight", "out"))
    code = assets / "code"
    revision = subprocess.check_output(
        ["git", "-C", str(code), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != "c08e08923c638fd0cf9721d1e937cf5d2ac86933":
        raise ValueError("Unexpected upstream revision")
    report = json.loads((preflight / "preflight.json").read_text())
    queries = json.loads((preflight / "inference.json").read_text())
    if not queries or report["prepared"] != len(queries):
        raise ValueError("Input set must pass the CPU preflight")
    if out.exists():
        raise FileExistsError(out)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled"
    )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose one available GPU")
    out.mkdir(parents=True)
    original = InferenceDataset.__getitem__

    def seeded(self, index):
        random.seed(173)
        np.random.seed(173)
        torch.manual_seed(173)
        return original(self, index)

    class SerialLoader(DataLoader):
        def __init__(self, *args, **kwargs):
            kwargs["num_workers"] = 0
            super().__init__(*args, **kwargs)

    InferenceDataset.__getitem__ = seeded
    torch.utils.data.DataLoader = SerialLoader
    os.chdir(code)
    sys.argv = [
        str(code / "scripts/inference.py"),
        "--config-name",
        "aipparel_inference",
        "--config-path",
        "../configs",
        "version=" + str(assets / "llava"),
        "vision_tower=" + str(assets / "clip"),
        "pre_trained=" + str(assets / "aipparel_pretrained.pth"),
        "inference_json=" + str(preflight / "inference.json"),
        "panel_classification="
        + str(code / "assets/data_configs/panel_classes_garmentcodedata.json"),
        "hydra.run.dir=" + str(out),
        "hydra.job.chdir=false",
    ]
    runpy.run_path(sys.argv[0], run_name="__main__")
    files = []
    for i, item in enumerate(report["rows"]):
        directory = out / "inference" / f"sample_{i}"
        matches = sorted(directory.glob("*pred*.json"))
        files.append(
            {
                **item,
                "predicted_specifications": [str(f.relative_to(out)) for f in matches],
            }
        )
    with (out / "pilot_outputs.json").open("x") as f:
        json.dump({"revision": revision, "rows": files}, f, indent=2)
    if not any(r["predicted_specifications"] for r in files):
        raise RuntimeError("The official editor produced no usable pattern")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "preflight", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
