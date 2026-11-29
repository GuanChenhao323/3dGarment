"""Estimate yaw from the RGB head outline before comparing garment actions."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from score_cap_unknown_camera import errors, observation


def head_outline(image):
    # Camera intrinsics and framing are fixed in this intervention.
    rgb = np.asarray(image.convert("RGB"))
    foreground = np.min(rgb, axis=2) < 245
    occupied = np.flatnonzero(foreground.any(axis=1))
    if len(occupied) < 32:
        raise ValueError("Incomplete RGB silhouette")
    top, bottom = occupied[[0, -1]]
    rows = np.rint(top + (bottom - top) * np.linspace(0.01, 0.08, 24)).astype(int)
    edges = []
    for row in rows:
        x = np.flatnonzero(foreground[row])
        if not len(x):
            raise ValueError("Head outline missing")
        edges.extend((x[0], x[-1]))
    return np.asarray(edges, dtype=float)


def estimate(outline, known):
    degrees = sorted(known)
    angles = np.arange(degrees[0], degrees[-1] + 1)
    templates = np.stack([known[d] for d in degrees])
    curves = np.stack([np.interp(angles, degrees, col) for col in templates.T])
    costs = np.abs(curves - outline[:, None]).mean(axis=0)
    best = np.flatnonzero(np.isclose(costs, costs.min(), rtol=0, atol=1e-10))
    return int(angles[best[np.argmin(np.abs(angles[best]))]]), float(costs.min())


def view(a, yaw):
    folder = a.views / str(yaw)
    base = read(a.views / "0/protocol.json")
    if read(folder / "protocol.json") != {**base, "yaw_degrees": yaw}:
        raise ValueError("Render controls differ")
    return folder, read(folder / "summary.json")


def outline(folder, gid, key, manifest):
    path = folder / gid.split("__")[-1] / (key + ".png")
    if digest(path) != manifest["image"]:
        raise ValueError("Changed RGB observation")
    with Image.open(path) as image:
        return head_outline(image)


def fit(a):
    angles = (-15, 0, 15)
    grid = {d: view(a, d) for d in angles}
    # One reference rendering supplies the same known avatar in every test.
    template_id = min(grid[0][1])
    known = {}
    for d, (folder, rows) in grid.items():
        known[d] = outline(
            folder, template_id, "keep0", rows[template_id]["renders"]["keep0"]
        )
    out = {}
    for yaw in a.query:
        folder, rows = view(a, yaw)
        for gid, item in rows.items():
            for key in ("plain0", "plain1", "gather0", "gather1"):
                m = item["renders"][key]
                prediction, residual = estimate(outline(folder, gid, key, m), known)
                out.setdefault(gid, {})[f"{yaw}/{key}"] = {
                    "angle": prediction,
                    "residual_px": residual,
                    "rgb": m["image"],
                }
    record_json(
        a.estimates,
        {
            "source": digest(Path(__file__)),
            "templates": list(angles),
            "template_id": template_id,
            "queries": a.query,
            "template_images": {
                str(d): m[template_id]["renders"]["keep0"]["image"]
                for d, (_, m) in grid.items()
            },
            "cases": out,
        },
    )


def grade(a, estimator_source=None):
    estimates = read(a.estimates)
    if estimates["source"] != digest(estimator_source or Path(__file__)):
        raise ValueError("Camera estimator changed")
    result = {}
    views = {}

    def cached(yaw):
        if yaw not in views:
            views[yaw] = view(a, yaw)
        return views[yaw]

    for gid, cases in estimates["cases"].items():
        for label, item in cases.items():
            yaw, key = label.split("/")
            src, src_data = cached(int(yaw))
            m = src_data[gid]["renders"][key]
            if m["image"] != item["rgb"]:
                raise ValueError("Query image changed")
            query = observation(src, gid, key, m)
            dest, dst_data = cached(item["angle"])
            manifests = dst_data[gid]["renders"]
            for repeat in range(2):
                good, bad = (
                    ("repair", "keep")
                    if key.startswith("plain")
                    else ("keep", "repair")
                )
                costs = []
                for arm in (good, bad):
                    name = arm + str(repeat)
                    if (
                        manifests[name]["mesh"]
                        != src_data[gid]["renders"][name]["mesh"]
                    ):
                        raise ValueError("Camera changed candidate geometry")
                    costs.append(
                        errors(query, observation(dest, gid, name, manifests[name]))
                    )
                result.setdefault(gid, {})[f"{label}/{repeat}"] = dict(
                    zip(
                        ("visible_cloth", "luminance", "gradient"),
                        (costs[1] - costs[0]).tolist(),
                    )
                )
    record_json(a.out, {"estimates": digest(a.estimates), "cases": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="task", required=True)
    for name in ("fit", "grade"):
        cmd = sp.add_parser(name)
        cmd.add_argument("--views", type=Path, required=True)
        cmd.add_argument("--estimates", type=Path, required=True)
        if name == "fit":
            cmd.add_argument("--query", type=int, nargs="+", required=True)
        else:
            cmd.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    (fit if args.task == "fit" else grade)(args)
