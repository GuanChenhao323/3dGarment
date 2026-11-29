"""Trace support-mask changes into the sewn native mesh before cloth relaxation."""

import argparse
import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
import yaml
from native_stitch_indices import load_indexed_native
from prepare_recovered_drapes import record_json


class AssemblyFailure(Exception):
    pass


def curves(path, resolution, indices):
    from pygarment.meshgen.boxmeshgen import BoxMesh

    mesh = BoxMesh(str(path), resolution)
    try:
        mesh.load()
    except AssertionError as exc:
        last = traceback.extract_tb(exc.__traceback__)[-1]
        raise AssemblyFailure(
            f"Native assertion at {Path(last.filename).name}:{last.lineno} in {last.name}"
        ) from exc
    positions = np.asarray(mesh.vertices) * 10
    result = {}
    for index in indices:
        seam = mesh.stitches[index]
        left, right = mesh._swap_stitch_ranges(seam)
        ids = [mesh.verts_loc_glob[seam.panel_1, i] for i in left]
        if ids != [mesh.verts_loc_glob[seam.panel_2, j] for j in right]:
            raise ValueError("Two edges do not share the assembled seam vertices")
        # The native mesher samples the sewing edges in order. Measure position
        # in the common world frame at fixed fractions of assembled arc length.
        points = positions[ids]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        if not np.all(np.isfinite(s)) or s[-1] <= 0:
            raise ValueError("Invalid assembled seam")
        use = np.r_[True, np.diff(s) > 0]
        x = np.linspace(0, s[-1], 33)
        result[index] = np.column_stack(
            [np.interp(x, s[use], col[use]) for col in points.T]
        )
    return result


def run(args):
    roster = json.loads((args.study / "roster.json").read_text())
    config = hashlib.sha256(args.config.read_bytes()).hexdigest()
    if roster["config"] != config:
        raise ValueError("Different native drape configuration")
    resolution = yaml.safe_load(args.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    args.out.mkdir(exist_ok=True, parents=True)
    for gid in roster["selected"]:
        batch, body, sid = gid.split("__")
        case = args.study / sid
        name = sid + "_specification.json"
        paths = {
            "native": args.dataset / batch / body / sid / name,
            **{k: case / k / name for k in ("raw", "generator", "named_edges")},
        }
        digests = {
            k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()
        }
        if digests["generator"] == digests["named_edges"]:
            continue
        target = args.out / (sid + ".json")
        protocol = {"id": gid, "config": config, "cad": digests}
        if target.exists():
            if json.loads(target.read_text())["protocol"] != protocol:
                raise ValueError("Conflicting saved assembly")
            continue
        native = json.loads(paths["native"].read_text())
        _, indexed = load_indexed_native(native)
        labels = {
            tuple(sorted((tuple(a), tuple(b)))): tag
            for (a, b), tag in json.loads((case / "groups.json").read_text())
        }
        keys = {i: tuple(sorted((s.a, s.b))) for i, s in indexed.items()}
        selected = {i: pair for i, pair in keys.items() if pair in labels}
        if set(selected.values()) != set(labels):
            raise ValueError("Unmapped target seam")
        states, failures = {}, {}
        for arm, path in paths.items():
            spec = json.loads(path.read_text())
            if (
                spec["pattern"]["stitches"] != native["pattern"]["stitches"]
                or spec["properties"]["units_in_meter"] != 100
            ):
                raise ValueError("Native stitch order, orientation or units changed")
            try:
                states[arm] = curves(path, resolution, selected)
            except AssemblyFailure as exc:
                failures[arm] = str(exc)
        rows = []
        for i, pair in selected.items():
            error = {
                arm: float(
                    np.linalg.norm(states[arm][i] - states["native"][i], axis=1).mean()
                )
                for arm in ("raw", "generator", "named_edges")
                if arm in states and "native" in states
            }
            rows.append(
                {
                    "index": i,
                    "pair": pair,
                    "group": labels[pair],
                    "mean_position_error_mm": error,
                }
            )
        record_json(
            target,
            {
                "protocol": protocol,
                "seams": rows,
                **({"failures": failures} if failures else {}),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "dataset", "config", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(parser.parse_args())
