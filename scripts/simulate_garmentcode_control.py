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
    parser.add_argument("--cpu", action="store_true", help="Use the native Warp CPU backend for a separate numerical control")
    parser.add_argument("--body", default="mean_all")
    parser.add_argument("--body-collider", type=Path)
    parser.add_argument("--body-measurements", type=Path)
    parser.add_argument("--invalid-face-metric", choices=("face_chart", "metric_projection"),
                        help="Replace only impossible sewing-triangle rest metrics during cloth initialization")
    registration = parser.add_mutually_exclusive_group()
    registration.add_argument("--registration", type=Path, help="JSON mapping native stitch indices to paired interior arclength fractions in sewing order")
    registration.add_argument("--material-graph", type=Path, help="Constraint graph with notch pairs in canonical panel-edge coordinates")
    parser.add_argument("--topology-registration", type=Path, help="Use this registration's triangle connectivity")
    parser.add_argument("--source-drape", type=Path, help="Use the material triangulation of this settled native OBJ")
    parser.add_argument("--continue-drape", action="store_true", help="Start the edited rest mesh in the source OBJ pose")
    args = parser.parse_args()
    if bool(args.body_collider) != bool(args.body_measurements):
        parser.error("Supply both the registered collider and body measurements")
    if args.topology_registration and not args.registration:
        parser.error("Topology control requires explicit target registration")
    if args.continue_drape and not args.source_drape:
        parser.error("Continuation requires a source drape")
    if args.source_drape and (args.registration or args.material_graph):
        parser.error("The source drape must use the native registration")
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
    if args.body_collider:
        collider = json.loads(args.body_collider.read_text())
        body = yaml.safe_load(args.body_measurements.read_text())["body"]
        if body["body_sample"] != collider["body"] or collider["segmentation"] not in ("ggg", "smpl"):
            raise ValueError("Body measurements and collider are not paired")
        paths.in_body_obj = args.body_collider.with_suffix(".ply")
        if hashlib.sha256(paths.in_body_obj.read_bytes()).hexdigest() != collider["ply_sha256"]:
            raise ValueError("Changed body collider")
        paths.in_body_mes = args.body_measurements
        paths.use_smpl_seg = collider["segmentation"] == "smpl"
        paths.body_seg = paths.body_seg.with_name("smpl_vert_segmentation.json" if paths.use_smpl_seg else "ggg_body_segmentation.json")
    uv = dict(
        config["render"]["config"]["uv_texture"], fabric_grain_texture_path=str(args.texture.resolve())
    )
    resolution = config["sim"]["config"]["resolution_scale"]
    if args.registration or args.material_graph:
        from native_seam_registration import RegisteredBoxMesh

        raw_marks = (args.registration or args.material_graph).read_bytes()
        declarations = json.loads(raw_marks)
        if args.material_graph:
            from native_stitch_indices import material_registrations

            from sewable.core.constraints import ConstraintGraph

            marks = material_registrations(args.spec, ConstraintGraph.from_json(declarations))
        else:
            if any(str(int(i)) != i for i in declarations):
                raise ValueError("Expected canonical native stitch indices")
            marks = {int(i): pairs for i, pairs in declarations.items()}
        if args.topology_registration:
            from native_seam_registration import FixedTopologyBoxMesh
            original = args.topology_registration.read_bytes()
            mesh = FixedTopologyBoxMesh(paths.in_g_spec, resolution, marks,
                                        {int(i): v for i, v in json.loads(original).items()})
        else:
            mesh = RegisteredBoxMesh(paths.in_g_spec, resolution, marks)
    elif args.source_drape:
        from native_drape_continuation import EditedBoxMesh, initialize, signature
        source_spec = args.source_drape.parent / (sid + "_specification.json")
        mesh = EditedBoxMesh(paths.in_g_spec, resolution, source_spec)
    else:
        mesh = BoxMesh(paths.in_g_spec, resolution)
    mesh.load()
    if args.source_drape:
        warm = mesh.verify(args.source_drape.parent / (sid + "_boxmesh.obj"), args.source_drape)
    mesh.serialize(paths, store_panels=False, uv_config=uv)
    if args.cpu:
        wp.config.kernel_cache_dir = str(Path.home() / "cache" / "garment-warp-cpu-1.0.0b6-kernels")
    wp.init()
    wp.set_device("cpu" if args.cpu else "cuda:0")
    cfg = SimConfig(config["sim"]["config"])
    if args.continue_drape:
        cfg.zero_gravity_steps = 0
        cfg.enable_attachment_constraint = False
        cfg.enable_body_smoothing = False
        cfg.min_sim_steps = 120
    cloth_type = Cloth
    if args.cpu:
        cfg.max_sim_time = max(3600, cfg.max_sim_time)

        class CpuCloth(Cloth):
            def run_frame(self):
                # On CPU, Warp exposes the mutable solver buffer directly to NumPy.
                self.current_verts = self.current_verts.copy()
                super().run_frame()

        cloth_type = CpuCloth
    start = time.monotonic()
    metric_record = None
    if args.invalid_face_metric:
        from native_face_rest_metrics import use_material_metric
        with use_material_metric(mesh, args.invalid_face_metric) as metric_record:
            garment = cloth_type(sid, cfg, paths, caching=False)
    else:
        garment = cloth_type(sid, cfg, paths, caching=False)
    if args.continue_drape:
        initialize(garment, warm)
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
    if args.cpu:
        import numpy as np

        if np.shares_memory(garment.current_verts, garment.last_verts):
            raise RuntimeError("Convergence check used an aliased previous CPU frame")
        report.update(backend="cpu", independent_previous_frame=True, wall_clock_cap_s=cfg.max_sim_time,
                      moving_vertices=int(garment.is_static()[1]), particles=len(garment.current_verts))
    if args.registration:
        report["registration_sha256"] = hashlib.sha256(raw_marks).hexdigest()
    if args.body_collider:
        report["body_collider_sha256"] = collider["ply_sha256"]
        report["body_measurements_sha256"] = hashlib.sha256(args.body_measurements.read_bytes()).hexdigest()
    if metric_record is not None:
        report["invalid_face_metric"] = metric_record
    if args.topology_registration:
        report["topology_registration_sha256"] = hashlib.sha256(original).hexdigest()
        report["remapped_panel_quality"] = mesh.panel_quality
    if args.material_graph:
        report["material_graph_sha256"] = hashlib.sha256(raw_marks).hexdigest()
        report["registered_stitches"] = len(marks)
    if args.source_drape:
        report["source_spec_sha256"] = signature(source_spec)
        report["source_drape_sha256"] = signature(args.source_drape)
        report["source_drape_path"] = str(args.source_drape.resolve())
        report["continued"] = args.continue_drape
        report["remapped_panel_quality"] = mesh.panel_quality
    with (args.out / "drape.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
