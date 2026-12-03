"""Test whether a sleeve-to-body clearance band distinguishes the same registered drape candidates."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
import yaml
from drape_transverse_sleeve_repair import read_seams
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_released_routed_seams import curve_distance
from test_shared_sleeve_reach_families import save
from trace_draped_seams import read_obj


def samples(curve):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    valid = np.r_[True, np.diff(d) > 0]
    if d[-1] <= 0:
        raise ValueError("Degenerate sleeve track")
    s = np.linspace(0, d[-1], 32)
    return np.column_stack([np.interp(s, d[valid], v[valid]) for v in curve.T])


def bands(values, reference, width):
    losses = []
    for name, x in values.items():
        mean = reference[name].mean()
        lo = max(0.0, mean - width)
        hi = mean + width
        losses.append(
            np.mean(
                (np.maximum(lo - x, 0) / (lo + 1.0e-6)) ** 2
                + (np.maximum(x - hi, 0) / (hi + 1.0e-6)) ** 2
            )
        )
    return float(np.mean(losses))


def run(a):
    meta = read(a.drape / "protocol.json")
    old = read(a.old / "protocol.json")
    if (
        digest(a.old / "protocol.json") != meta["old"]
        or digest(a.config) != old["config"]
        or a.body.name != "mean_all.obj"
    ):
        raise ValueError("Expected registered drape and default body frame")
    sim = yaml.safe_load(a.config.read_text())["sim"]["config"]
    if sim["options"]["enable_body_smoothing"]:
        raise ValueError("Need the actual final body surface")
    vertices, faces = read_obj(a.body)
    vertices *= 100  # Body OBJ is in metres; native body scale is 100 cm/m, and read_obj includes 10 mm/cm.
    vertices[:, 1] += max(0.0, -vertices[:, 1].min())
    with (a.drape / "scores.csv").open(newline="") as f:
        frozen = list(csv.DictReader(f))
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "body": digest(a.body),
            "scores": digest(a.drape / "scores.csv"),
            "points_per_edge": 32,
            "widths_mm": [3, 10],
            "reference": "opposite native target start",
            "formula": "Zhang et al. eq. 6 and 8 adapted to four sleeve cap seam tracks and closest body triangle",
        },
    )
    cache = {}

    def surface(label, i):
        if label in meta["choices"]:
            value = meta["choices"][label]
            reuse = value["reused"]
            folder = a.old / reuse if reuse else a.drape / label
            checksum = old["inputs"][reuse] if reuse else value["edited"]
        else:
            folder = a.old / label
            checksum = old["inputs"][label]
        if (folder, i) not in cache:
            (src,) = folder.glob("*_specification.json")
            dest = folder / str(i)
            d = read(dest / "drape.json")
            mesh = Path(d["final_mesh"])
            if (
                digest(src) != checksum
                or digest(mesh) != read(dest / "registered.json")["mesh"]
            ):
                raise ValueError("Source or target mesh changed")
            with TemporaryDirectory(dir=a.out) as td:
                curves = read_seams(read(src), mesh, sim["resolution_scale"], Path(td))
            near = {
                k: np.sqrt(
                    np.maximum(
                        0,
                        igl.point_mesh_squared_distance(samples(v), vertices, faces)[0],
                    )
                )
                for k, v in curves.items()
            }
            if not all(np.isfinite(x).all() for x in near.values()):
                raise ValueError("Invalid clearance")
            cache[folder, i] = (curves, near)
        return cache[folder, i]

    rows = []
    for row in frozen:
        h = row["history"]
        target = row["target"]
        view = row["receipt"]
        i = int(row["start"])
        quality = int(row["quality"])
        for width in (3, 10):
            loss = repeat = None
            if quality:
                a0, obs = surface(view + "_as_" + h, i)
                b, ref = surface(target + "_target", 1 - i)
                _, again = surface(target + "_target", i)
                xyz = float(np.mean([curve_distance(a0[k], b[k]) for k in a0]))
                if abs(xyz - float(row["cap_distance_mm"])) > 1e-6:
                    raise ValueError("Mismatch with registered geometry score")
                loss = bands(obs, ref, width)
                repeat = bands(again, ref, width)
            rows.append(
                {
                    "receipt": view,
                    "history": h,
                    "target": target,
                    "start": i,
                    "width_mm": width,
                    "quality": quality,
                    "loss": loss,
                    "reference_repeat_loss": repeat,
                }
            )
    if len(rows) != 32:
        raise ValueError("Expected full registered pilot")
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("drape", "old", "config", "body", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
