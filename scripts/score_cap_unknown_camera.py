"""Use an unseen target yaw to compare nominal, supplied and jointly searched camera angles."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from score_cap_view_alignment import loss
from score_rendered_appearance import features, scores


def observation(folder, gid, key, manifest):
    base = folder / gid.split("__")[-1]
    mask = base / (key + "_visible.png")
    picture = base / (key + ".png")
    if digest(mask) != manifest["mask"] or digest(picture) != manifest["image"]:
        raise ValueError("Changed test image")
    with Image.open(mask) as image:
        visible = np.array(image, dtype=bool)
    with Image.open(picture) as image:
        appearance = features(image)
    return visible, appearance


def errors(query, candidate):
    lum, grad = scores(query[1], candidate[1])
    return np.array([loss(query[0], candidate[0]), -lum, -grad])


def run(a):
    grid = tuple(a.grid)
    trials = (-10, 10)
    if len(grid) != len(set(grid)) or not grid or set(grid).intersection(trials):
        raise ValueError("Candidate camera grid must exclude the query views")
    folders = {y: a.views / str(y) for y in (0, *grid, *trials)}
    docs = {k: read(v / "summary.json") for k, v in folders.items()}
    protocol = read(folders[0] / "protocol.json")
    for yaw, folder in folders.items():
        p = read(folder / "protocol.json")
        if p != {**protocol, "yaw_degrees": yaw} or set(docs[yaw]) != set(docs[0]):
            raise ValueError("Camera study controls differ")
    result = {}
    for gid in docs[0]:
        data = {}
        for yaw, folder in folders.items():
            for k, m in docs[yaw][gid]["renders"].items():
                if m["mesh"] != docs[0][gid]["renders"][k]["mesh"]:
                    raise ValueError("Camera changed a simulation")
                data[yaw, k] = observation(folder, gid, k, m)
        rows = {}
        for yaw in trials:
            for kind, good, bad in (
                ("plain", "repair", "keep"),
                ("gather", "keep", "repair"),
            ):
                for i in range(2):
                    q = data[yaw, kind + str(i)]
                    for j in range(2):
                        arms = (good + str(j), bad + str(j))
                        name = f"{yaw}/{kind}{i}/{j}"
                        rows[name] = {}
                        for method, angles in (
                            ("nominal", [0]),
                            ("known", [yaw]),
                            ("search", grid),
                        ):
                            err = np.array(
                                [
                                    [errors(q, data[v, arm]) for v in angles]
                                    for arm in arms
                                ]
                            )
                            diff = np.min(err[1], axis=0) - np.min(err[0], axis=0)
                            rows[name][method] = dict(
                                zip(
                                    ("visible_cloth", "luminance", "gradient"),
                                    diff.tolist(),
                                )
                            )
        result[gid] = rows
    record_json(
        a.out,
        {
            "source": digest(Path(__file__)),
            "views": {str(k): digest(p / "summary.json") for k, p in folders.items()},
            "query_angles": list(trials),
            "candidate_angles": list(grid),
            "cases": result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--grid", nargs="+", type=int, default=[-15, 0, 15])
    run(p.parse_args())
