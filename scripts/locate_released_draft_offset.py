"""Locate discrepancies between an untouched native redraft and the public pattern."""

import argparse
import csv
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from probe_cap_anchor_ambiguity import max_difference

from sewable.core.pattern import load_garmentcode


def compare(a):
    roster = read(a.registry)["cases"]
    with a.scores.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["method"] == "transferred" and r["selected"] == "1"
        ]
    for r in rows:
        gid = roster[int(r["rank"]) - 1]
        folder = a.dataset.joinpath(*gid.split("__"))
        release = load_garmentcode(read(folder / (folder.name + "_specification.json")))
        untouched = load_garmentcode(native_spec(gid, folder, None))
        forced = load_garmentcode(native_spec(gid, folder, float(r["ratio"])))
        if abs(max_difference(release, forced) - float(r["draft_error_mm"])) > 1e-6:
            raise ValueError("Registered native replay changed")
        if release.panels.keys() != untouched.panels.keys():
            raise ValueError("Distinct native panel roster")
        for name, panel in release.panels.items():
            other = untouched.panels[name]
            if not np.array_equal(panel.endpoints, other.endpoints):
                raise ValueError("Changed material topology")
            errors = np.array(
                [
                    [
                        np.linalg.norm(e.point(t) - f.point(t))
                        for t in (0.0, 0.25, 0.5, 0.75)
                    ]
                    for e, f in zip(panel.edges, other.edges, strict=True)
                ]
            )
            edge, i = np.unravel_index(errors.argmax(), errors.shape)
            yield {
                "rank": r["rank"],
                "panel": name,
                "max_mm": float(errors.max()),
                "max_vertex_mm": float(errors[:, 0].max()),
                "edge": int(edge),
                "t": i / 4,
                "curve_type": panel.edges[edge].kind,
                "overriding_ratio_mm": max_difference(untouched, forced),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "dataset", "scores", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(compare(a))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
