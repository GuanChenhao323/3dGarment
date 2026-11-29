"""Select a cap action from rendered luminance and two simulations of each candidate."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from score_rendered_appearance import features


def compare(query, keep, repair):
    # Positive differences favor preserving the incoming sleeve.
    advantage = np.abs(repair - query).mean(axis=0) - np.abs(keep - query).mean(axis=0)
    gap = np.maximum(
        keep.min(axis=0) - repair.max(axis=0), repair.min(axis=0) - keep.max(axis=0)
    )
    stable = gap > 1 / 255
    return {
        "pooled": float(advantage.mean()),
        "separated": float(advantage[stable].mean()) if stable.any() else None,
    }


def run(images, out):
    cases = {}
    for gid, case in read(images / "summary.json").items():
        folder = images / gid.split("__")[-1]
        frames = {}
        for key, meta in case["renders"].items():
            path = folder / (key + ".png")
            if digest(path) != meta["image"]:
                raise ValueError("Changed RGB input")
            with Image.open(path) as im:
                frames[key] = features(im)[0]
        keys = ["keep0", "keep1", "repair0", "repair1"]
        rows = {}
        for kind in ("plain", "gather"):
            for i in range(2):
                key = kind + str(i)
                scores = dict.fromkeys(("pooled", "separated"))
                if key in frames and all(k in frames for k in keys):
                    keep = np.stack([frames["keep0"], frames["keep1"]])
                    repair = np.stack([frames["repair0"], frames["repair1"]])
                    scores = compare(frames[key], keep, repair)
                rows[key] = scores
        cases[gid] = rows
    counts = {}
    for method in ("pooled", "separated"):
        passed = [
            [
                v[method] is not None
                and v[method] * (1 if k.startswith("gather") else -1) > 0
                for k, v in rows.items()
            ]
            for rows in cases.values()
        ]
        counts[method] = {
            "queries": sum(map(sum, passed)),
            "garments": sum(map(all, passed)),
        }
    record_json(
        out,
        {
            "source": digest(Path(__file__)),
            "images": digest(images / "summary.json"),
            "counts": counts,
            "cases": cases,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    run(args.images, args.out)
