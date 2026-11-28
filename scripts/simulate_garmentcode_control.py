"""Simulate a native or repaired specification using the authors' GarmentCode/Warp checkout.

Run from the directory containing GarmentCode's system.json, with the two upstream
source directories on PYTHONPATH. The output includes the mesh, final shape and
diagnostics in the original body coordinate system.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "out", "config", "texture"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--body", default="mean_all")
    parser.add_argument("--registration", type=Path, help="JSON mapping native stitch indices to paired interior arclength fractions in sewing order")
    args = parser.parse_args()
    suffix = "_specification.json"
    if not args.spec.name.endswith(suffix):
        parser.error(f"Specification must end in {suffix}")
    import warp as wp
    from pygarment.meshgen.boxmeshgen import BoxMesh
    from pygarment.meshgen.garment import Cloth
    from pygarment.meshgen.sim_config import PathCofig, SimConfig
    from pygarment.meshgen.simulation import sim_frame_sequence

    config = yaml.safe_load(args.config.read_text())
    sid = args.spec.name[: -len(suffix)]
    paths = PathCofig(args.spec.parent, args.out, sid, body_name=args.body)
    uv = dict(
        config["render"]["config"]["uv_texture"], fabric_grain_texture_path=str(args.texture.resolve())
    )
    resolution = config["sim"]["config"]["resolution_scale"]
    if args.registration:
        from native_seam_registration import RegisteredBoxMesh

        raw_marks = args.registration.read_bytes()
        declarations = json.loads(raw_marks)
        if any(str(int(i)) != i for i in declarations):
            raise ValueError("Expected canonical native stitch indices")
        marks = {int(i): pairs for i, pairs in declarations.items()}
        mesh = RegisteredBoxMesh(paths.in_g_spec, resolution, marks)
    else:
        mesh = BoxMesh(paths.in_g_spec, resolution)
    mesh.load()
    mesh.serialize(paths, store_panels=False, uv_config=uv)
    wp.init()
    wp.set_device("cuda:0")
    cfg = SimConfig(config["sim"]["config"])
    start = time.monotonic()
    garment = Cloth(sid, cfg, paths, caching=False)
    sim_frame_sequence(garment, cfg, store_usd=False, verbose=False)
    garment.save_frame()
    report = {
        "frame": int(garment.frame),
        "elapsed_s": time.monotonic() - start,
        "static": bool(garment.is_static()[0]),
        "self_collisions": int(garment.count_self_intersections()),
        "body_collisions": int(garment.count_body_intersections()),
        "final_mesh": str(paths.g_sim),
    }
    if args.registration:
        report["registration_sha256"] = hashlib.sha256(raw_marks).hexdigest()
    with (args.out / "drape.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
