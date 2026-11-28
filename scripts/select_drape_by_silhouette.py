"""Choose a draped repair using only the input front silhouette and the known body and camera."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
import yaml
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from score_drape_cohort import paired


def mesh(path, scale):
    m = trimesh.load(path, force="mesh", process=False)
    return np.asarray(m.vertices) * scale, np.asarray(m.faces)


def raster(vertices, faces, config):
    width, height = config["resolution"]
    if width != height:
        raise ValueError("Expected square released render")
    # GarmentCode rotates the whole OpenGL camera pose about the world origin.
    rx = Rotation.from_euler("x", -15, degrees=True).as_matrix()
    ry = Rotation.from_euler("y", 20, degrees=True).as_matrix()
    cam = vertices @ (ry @ rx) - np.asarray(config["front_camera_location"])
    if np.any(cam[:, 2] >= -0.05):
        raise ValueError("Unexpected geometry behind front clipping plane")
    focal = height / (2 * np.tan(np.pi / 12))
    xy = cam[:, :2] / -cam[:, 2, None] * np.array([focal, -focal])
    xy += [width / 2, height / 2]
    # Average two-by-two subpixels and use the same half-coverage rule as the input alpha.
    integer_xy = np.floor(2 * xy).astype(int)
    out = Image.new("1", (2 * width, 2 * height))
    draw = ImageDraw.Draw(out)
    for triangle in integer_xy[faces].reshape(-1, 6).tolist():
        draw.polygon(triangle, fill=1)
    return np.asarray(out).reshape(height, 2, width, 2).sum(axis=(1, 3)) >= 2


def overlap(a, b):
    return float(np.count_nonzero(a & b) / np.count_nonzero(a | b))


def observed(dataset, gid):
    batch, body, sid = gid.split("__")
    p = dataset / batch / body / sid / (sid + "_render_front.png")
    with Image.open(p) as im:
        if im.mode != "RGBA":
            raise ValueError("Expected original foreground alpha")
        return np.asarray(im.getchannel("A")) >= 128


def measure(study, dataset, config, body_mask, cohort, frames, index, calibration):
    own = frames[index]
    gid = cohort["id"]
    batch, body, sid = gid.split("__")
    if body != "default_body":
        raise ValueError("Unexpected body")
    result = {"id": gid, "arms": {}}
    if calibration:
        released = dataset / batch / body / sid / (sid + "_sim.ply")
        mask = body_mask | raster(*mesh(released, 0.01), config)
        result["released_mesh_iou"] = overlap(own, mask)
    by_mesh = {}
    for arm in ("raw", "model", "length"):
        rec = json.loads(
            (study / "simulations" / sid / arm / "result.json").read_text()
        )
        if rec["protocol"]["id"] != gid or rec["protocol"]["arm"] != arm:
            raise ValueError("Wrong result record")
        if rec.get("failure"):
            result["arms"][arm] = {"failure": rec["failure"]}
            continue
        path = rec["drape"]["final_mesh"]
        if path not in by_mesh:
            mask = body_mask | raster(*mesh(path, 0.01), config)
            scores = [overlap(mask, frame) for frame in frames]
            by_mesh[path] = {
                "image_iou": scores,
                "own_iou": scores[index],
                "donor_iou": scores[(index + 1) % len(scores)],
            }
        result["arms"][arm] = {
            **by_mesh[path],
            "surface_mm": cohort["arms"][arm]["surface_mm"],
            "geometry": rec["protocol"]["spec_sha256"],
        }
    return result


def report(records):
    complete = [
        r["arms"] for r in records if all("own_iou" in a for a in r["arms"].values())
    ]
    out = {"designs": len(records), "complete_drapes": len(complete), "policies": {}}
    for options in (("raw", "model"), ("raw", "length"), ("raw", "model", "length")):
        for key in ("own_iou", "donor_iou"):
            winners = [max(options, key=lambda arm: r[arm][key]) for r in complete]
            selected = [
                r[w]["surface_mm"] for r, w in zip(complete, winners, strict=True)
            ]
            out["policies"]["+".join(options) + "/" + key] = {
                "selected": dict(Counter(winners)),
                "vs_raw": paired(selected, [r["raw"]["surface_mm"] for r in complete]),
                "vs_model": paired(
                    selected, [r["model"]["surface_mm"] for r in complete]
                ),
                "vs_donor_or_own": paired(
                    selected,
                    [
                        r[
                            max(
                                options,
                                key=lambda arm: r[arm][
                                    "donor_iou" if key == "own_iou" else "own_iou"
                                ],
                            )
                        ]["surface_mm"]
                        for r in complete
                    ],
                ),
            }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "body", "dataset", "config", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    cases = json.loads((args.study / "metrics.json").read_text())["cases"]
    ids = (args.study / "ids.txt").read_text().splitlines()
    if len(set(ids)) != 36 or [r["id"] for r in cases] != ids:
        raise ValueError("Expected complete 36-design roster")
    cases = cases[:3] if args.pilot else cases[3:]
    config = yaml.safe_load(args.config.read_text())["render"]["config"]
    body, faces = mesh(args.body, 1)
    body[:, 1] -= min(float(body[:, 1].min()), 0)
    body_mask = raster(body, faces, config)
    front = [observed(args.dataset, r["id"]) for r in cases]
    rows = []
    for i, r in enumerate(cases):
        own = front[i]
        if own.shape != body_mask.shape:
            raise ValueError("Incompatible camera raster")
        rows.append(
            measure(
                args.study,
                args.dataset,
                config,
                body_mask,
                r,
                front,
                i,
                args.pilot,
            )
        )
    with args.out.open("x") as f:
        json.dump({"summary": report(rows), "cases": rows}, f, indent=2)


if __name__ == "__main__":
    main()
