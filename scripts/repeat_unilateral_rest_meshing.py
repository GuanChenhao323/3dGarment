"""Repeat native rest meshing in fresh, identically seeded processes on source-equivalent cuts."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    if isinstance(x, float):
        return round(x, 10) or 0.0
    return x


def mesh_one(path, resolution, out):
    random.seed(0)
    np.random.seed(0)
    from pygarment.meshgen.boxmeshgen import BoxMesh

    mesh = BoxMesh(str(path), resolution)
    mesh.load()
    vertices = np.asarray(mesh.vertices)
    # Dimensionless integer grid at 10^-8 mm; coordinates in the mesh are centimetres.
    xyz = np.rint(vertices * 1e9).astype("<i8")
    points, ids = np.unique(xyz, axis=0, return_inverse=True)
    faces = np.sort(ids.ravel()[np.array(mesh.faces)], axis=1)
    faces = faces[np.lexsort(faces.T[::-1])].astype("<i8")
    out.write_text(
        json.dumps(
            {
                "vertices": len(vertices),
                "faces": len(faces),
                "point_hash": hashlib.sha256(points.tobytes()).hexdigest(),
                "mesh_hash": hashlib.sha256(
                    points.tobytes() + faces.tobytes()
                ).hexdigest(),
            }
        )
    )


def run(a):
    proto = read(a.assembly / "protocol.json")
    if (
        digest(a.assembly / "routes.csv")
        != proto["cut_routes" if a.rounding_controls else "routes"]
        or digest(a.assembly / "release_config.yaml") != proto["settings"]
    ):
        raise ValueError("Different assembly")
    if a.rounding_controls:
        controls = read(a.assembly / "rounding_controls/protocol.json")
        if controls["assembly"] != digest(a.assembly / "protocol.json"):
            raise ValueError("Different rounding controls")
        keys = {
            r["method"]: r["cut"]
            for r in controls["runs"]
            if r["method"] in ("target", "exact_round_trip")
        }
        if len(keys) != 2:
            raise ValueError("Missing exact-path control")
    else:
        routes = [
            r
            for r in table(a.assembly / "routes.csv")
            if r["method"] == "source_model" and r["step"] == "repair"
        ]
        keys = {
            "source": routes[0]["reference"],
            **{r["changed"]: r["cut"] for r in routes},
        }
    resolution = load_yaml(a.assembly / "release_config.yaml")["sim"]["config"][
        "resolution_scale"
    ]
    records = []
    a.out.mkdir(parents=True, exist_ok=True)
    for kind, key in keys.items():
        (spec,) = (a.assembly / "cuts" / key).glob("*_specification.json")
        for rounding in (False, True):
            for attempt in (1, 2):
                dest = a.out / f"{kind}_{int(rounding)}_{attempt}.json"
                with TemporaryDirectory(dir=a.out) as td:
                    path = Path(td) / spec.name
                    if rounding:
                        path.write_text(
                            json.dumps(
                                rounded(read(spec)),
                                sort_keys=True,
                                separators=(",", ":"),
                            )
                        )
                    else:
                        path.write_bytes(spec.read_bytes())
                    if not dest.exists():
                        encoded = Path(td) / "fingerprint.json"
                        subprocess.run(
                            [
                                sys.executable,
                                str(Path(__file__).resolve()),
                                "--one",
                                str(path),
                                "--resolution",
                                str(resolution),
                                "--out",
                                str(encoded),
                            ],
                            check=True,
                            env={
                                **os.environ,
                                "PYTHONHASHSEED": "0",
                                "OMP_NUM_THREADS": "1",
                            },
                        )
                        result = read(encoded)
                        result.update(
                            input_hash=digest(path), script=digest(Path(__file__))
                        )
                        encoded.write_text(json.dumps(result))
                        encoded.replace(dest)
                    result = read(dest)
                    if result["input_hash"] != digest(path) or result[
                        "script"
                    ] != digest(Path(__file__)):
                        raise ValueError("Changed rest mesh input or test")
                records.append(
                    {
                        "kind": kind,
                        "rounded": int(rounding),
                        "repeat": attempt,
                        **result,
                    }
                )
    atomic_table(a.out / "scores.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assembly", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--one", type=Path)
    p.add_argument("--resolution", type=float)
    p.add_argument(
        "--rounding-controls",
        action="store_true",
        help="Compare an exact edited target with the same parameters replayed through repair.",
    )
    args = p.parse_args()
    if args.one:
        mesh_one(args.one, args.resolution, args.out)
    else:
        run(args)
