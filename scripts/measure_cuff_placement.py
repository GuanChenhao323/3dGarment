"""Compare cuff pose recovery against native redrafts using both placement conventions."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation


def vertices(panel):
    xy = np.asarray(panel["vertices"], dtype=float)
    return np.column_stack((xy, np.zeros(len(xy))))


def coords(panel, axes):
    return (
        Rotation.from_euler(axes, panel["rotation"], degrees=True).apply(
            vertices(panel)
        )
        + panel["translation"]
    )


def compare_placements(source, received, reference, names):
    truth = reference["pattern"]["panels"]
    original = source["pattern"]["panels"]
    observed = received["pattern"]["panels"]
    unit = 1000 / received["properties"]["units_in_meter"]
    if any(
        s["properties"]["units_in_meter"] != received["properties"]["units_in_meter"]
        for s in (source, reference)
    ):
        raise ValueError("Different native units")
    scores = {}
    for placement, frame in (
        ("unchanged", None),
        ("center_draft", "XYZ"),
        ("center_mesh", "xyz"),
    ):
        panels = {n: deepcopy(observed[n]) for n in names}
        if frame:
            for n, p in panels.items():
                delta = coords(original[n], frame).mean(0) - coords(p, frame).mean(0)
                p["translation"] = (np.asarray(p["translation"]) + delta).tolist()
        for metric, axes in (("draft", "XYZ"), ("mesh", "xyz")):
            scores[placement + "_" + metric + "_mm"] = max(
                unit
                * np.linalg.norm(coords(p, axes) - coords(truth[n], axes), axis=1).max()
                for n, p in panels.items()
            )
    return scores
