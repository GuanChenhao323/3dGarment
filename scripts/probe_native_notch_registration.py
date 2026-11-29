"""Measure material registration in native sewn meshes for marked straight muslin coupon geometries."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

NOTCH_MM = 30.0


def coupon(short, excess, mode):
    long = short + excess

    def panel(length, fractions, is_short):
        x = [round(f * length / 10, 12) for f in fractions]
        if not is_short:
            x.reverse()
        height = 10 if is_short else -10
        verts = [[v, 0] for v in x] + [[x[-1], height], [x[0], height]]
        return {
            "vertices": verts,
            "edges": [
                {"endpoints": [i, (i + 1) % len(verts)]} for i in range(len(verts))
            ],
            "rotation": [0, 0, 0],
            "translation": [0, 0, 0],
        }

    f = NOTCH_MM / short
    g = NOTCH_MM / long if mode == "marked" else f
    short_f = [0, 1] if mode == "whole" else [0, f, 1 - f, 1]
    long_f = [0, 1] if mode == "whole" else [0, g, 1 - g, 1]
    n = len(short_f) - 1
    panels = {"short": panel(short, short_f, True), "long": panel(long, long_f, False)}
    return {
        "pattern": {
            "panels": panels,
            "panel_order": ["short", "long"],
            "stitches": [
                [{"panel": "short", "edge": i}, {"panel": "long", "edge": n - 1 - i}]
                for i in range(n)
            ],
        },
        "parameters": {},
        "parameter_order": [],
        "properties": {
            "curvature_coords": "relative",
            "normalize_panel_translation": False,
            "normalized_edge_loops": True,
            "units_in_meter": 100,
        },
    }


def measure(path, short, excess, resolution, marks=None, probes=None):
    from pygarment.meshgen.boxmeshgen import BoxMesh

    if marks:
        from native_seam_registration import RegisteredBoxMesh

        mesh = RegisteredBoxMesh(str(path), resolution, marks)
    else:
        mesh = BoxMesh(str(path), resolution)
    mesh.load()
    pairs = {}
    for seam in mesh.stitches:
        ix, iy = mesh._swap_stitch_ranges(seam)
        if (seam.panel_1, seam.panel_2) != ("short", "long") or len(ix) != len(iy):
            raise ValueError("Unexpected native seam encoding")
        for i, j in zip(ix, iy, strict=True):
            global_i = mesh.verts_loc_glob["short", i]
            if global_i != mesh.verts_loc_glob["long", j]:
                raise ValueError(
                    "The two material points do not share a sewn mesh vertex"
                )
            pos = (
                float(mesh.panels["short"].panel_vertices[i][0]) * 10,
                float(mesh.panels["long"].panel_vertices[j][0]) * 10,
            )
            if global_i in pairs and not np.allclose(pairs[global_i], pos):
                raise ValueError(
                    "A shared mesh vertex has inconsistent material coordinates"
                )
            pairs[global_i] = pos
    samples = np.asarray(sorted(pairs.values()))
    x, y = (samples - samples[0]).T
    if not np.all(np.diff(x) > 0) or not np.all(np.diff(y) > 0):
        raise ValueError("Sewing correspondence is not increasing")
    np.testing.assert_allclose((x[-1], y[-1]), (short, short + excess), atol=1e-6)
    anchors = np.array([NOTCH_MM, short - NOTCH_MM])
    matched = np.interp(anchors, x, y)
    correct = np.array([NOTCH_MM, short + excess - NOTCH_MM])
    result = {
        "sewn_vertices": len(x),
        "notch_errors_mm": (matched - correct).tolist(),
        "excess_in_middle_mm": float(np.diff(matched)[0] - np.diff(anchors)[0]),
    }
    if probes is not None:
        if np.any(np.asarray(probes) < 0) or np.any(np.asarray(probes) > short):
            raise ValueError("Probe outside measured seam")
        result["mapped_mm"] = np.interp(probes, x, y).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    rows = []
    with TemporaryDirectory() as work:
        for short in (180, 280):
            for excess in (0, 5, 15, 25):
                for mode in ("whole", "split_uniform", "marked", "registered"):
                    path = (
                        Path(work)
                        / f"coupon_{short}_{excess}_{mode}_specification.json"
                    )
                    path.write_text(
                        json.dumps(
                            coupon(
                                short, excess, "whole" if mode == "registered" else mode
                            )
                        )
                    )
                    marks = None
                    if mode == "registered":
                        u, v = NOTCH_MM / short, NOTCH_MM / (short + excess)
                        marks = {0: [[u, v], [1 - u, 1 - v]]}
                    for resolution in (1.0, 0.5):
                        values = measure(path, short, excess, resolution, marks)
                        rows.append(
                            {
                                "short_mm": short,
                                "excess_mm": excess,
                                "mode": mode,
                                "mesh_resolution_cm": resolution,
                                **values,
                            }
                        )
    with a.out.open("x") as out:
        json.dump(
            {"source": "https://doi.org/10.1186/s40691-023-00364-6", "cases": rows},
            out,
            indent=2,
        )


if __name__ == "__main__":
    main()
