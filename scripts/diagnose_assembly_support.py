"""Rank-4 diagnostic only. Support upper free edges vertically from gravity onset."""

import argparse
from pathlib import Path

import numpy as np
from diagnose_assembly_stages import intersections
from predict_stitch_program import digest, read, record_json

from sewable.core.pattern import Pattern
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints, seam_alignment
from sewable.pipeline.xpbd_warp import simulate_warp


def upper(mesh):
    sewn = {key for a, b, _ in mesh.stitch_refs for key in (a, b)}
    level = (mesh.x[:, 1].max() + mesh.x[:, 1].min()) / 2
    top = [
        ids
        for key, ids in mesh.edge_vertices.items()
        if key not in sewn and mesh.x[ids, 1].mean() > level
    ]
    return np.unique(np.concatenate(top)), len(top)


class VerticalSupport:
    """At frame 39 capture heights, then clamp only downward motion at selected vertices."""

    def __init__(self, ids, cfg, release):
        self.ids = ids
        self.start = cfg.zero_gravity_frames * cfg.substeps
        self.stop = release * cfg.substeps
        self.steps = 0

    def initialize(self, cs, x):
        self.steps = 0
        return x

    def accept(self, x):
        self.steps += 1
        if self.steps == self.start:
            self.level = x[self.ids, 1].copy()
        elif self.start < self.steps <= self.stop:
            x[self.ids, 1] = np.maximum(x[self.ids, 1], self.level)
        return x


def run(original, controls, out, cases, scores, repairs_only=False):
    out.mkdir(exist_ok=True, parents=True)
    config = read(original / "protocol.json")
    if read(controls / "protocol.json")["base"] != digest(
        original / "protocol.json"
    ) or config["simulator"] != digest(Path("sewable/pipeline/xpbd_warp.py")):
        raise ValueError("Wrong simulator or controls")
    cfg = XPBDConfig.from_dict(config["config"])
    if (cfg.zero_gravity_frames, cfg.frame_cap, cfg.device) != (40, 240, "cpu"):
        raise ValueError("Unexpected control configuration")
    body = procedural_body()
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "repairs_only": repairs_only,
            "cases": digest(cases / "protocol.json"),
            "scores": digest(scores / "protocol.json"),
            "original": digest(original / "protocol.json"),
            "controls": digest(controls / "protocol.json"),
            "counter": digest(Path(__file__).with_name("diagnose_assembly_stages.py")),
        },
    )
    for name, release in [
        ("reference", 240),
        ("reference", 120),
        ("raw", 240),
        ("equal", 240),
        ("predicted", 240),
    ]:
        if repairs_only and name not in ("equal", "predicted"):
            continue
        dest = out / f"{name}_{release}.json"
        path = (
            controls / "004_procedural_reference"
            if name == "reference"
            else original / f"004_{name}"
        )
        source = read(path / "source.json")
        if (
            source["rank"] != 4
            or source["arm"] != name
            or digest(path / "pattern.npz")
            != read(path / "result.json")["xpbd"]["sha256"]
        ):
            raise ValueError("Mismatched input")
        if name in ("equal", "predicted"):
            from trace_generated_assembly import prepare

            p, _, replayed = prepare(cases, scores, 4, name)
            if replayed["pattern"] != source["pattern"]:
                raise ValueError("Changed repair")
        else:
            p = Pattern.from_json(source["pattern"])
        mesh = mesh_pattern(p, config["mesh_mm"], use_triangle=True)
        mesh.x = place_metadata(mesh, p)
        ids, n = upper(mesh)
        with np.load(path / "pattern.npz") as z:
            np.testing.assert_array_equal(mesh.x, z["start"])
            np.testing.assert_array_equal(mesh.faces, z["faces"])
            np.testing.assert_array_equal(mesh.rest_2d, z["rest"])
            prior = {int(i): x for i, x in zip(z["frames"], z["history"]) if i < 40}
        nodes = build_constraints(mesh, cfg).node
        support = VerticalSupport(ids, cfg, release)
        series = []

        def observe(
            f, x, info, prior=prior, mesh=mesh, nodes=nodes, ids=ids, series=series
        ):
            if f in prior:
                np.testing.assert_array_equal(x.astype(np.float32), prior[f])
            if f >= 39:
                hits, remote, same = intersections(x, mesh, nodes)
                dist = body.sdf(x)
                series.append(
                    {
                        "frame": f,
                        "raw_hits": hits,
                        "nonlocal_hits": remote,
                        "same_panel": same,
                        "peak_y_mm": float(x[:, 1].max()),
                        "upper_y_mm": float(x[ids, 1].mean()),
                        "inside": int((dist < 0).sum()),
                        "near": int((dist <= 5).sum()),
                        "gap_mm": float(np.mean(seam_alignment(x, mesh)[0])),
                        "moving": info["moving_fraction"],
                    }
                )
            return False

        result = simulate_warp(mesh, body, cfg, callback=observe, step_filter=support)
        if len(series) != 201 or result.meta["stopped_by"] != "frame_cap":
            raise ValueError("Incomplete support test")
        if (
            release == 120
            and series[:81] != read(out / "reference_240.json")["series"][:81]
        ):
            raise ValueError("Control diverged before release")
        record_json(
            dest,
            {
                "source": digest(path / "source.json"),
                "edges": n,
                "points": len(ids),
                "series": series,
                "static_frame": result.static_frame,
            },
        )
        print(name, release, n, len(ids), result.static_frame, series[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "controls", "out", "cases", "scores"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--repairs-only", action="store_true")
    run(**vars(parser.parse_args()))
