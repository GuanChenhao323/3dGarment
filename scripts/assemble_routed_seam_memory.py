"""Follow frozen endpoint actions into the GarmentCode sewn pre-drape mesh."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import yaml
from compare_drape_surfaces import directed as surface_distance, read_surface
from compare_visible_repairs import pair
from export_repair_spec import native_edges
from infer_shared_construction_factors import oriented_lengths
from native_stitch_indices import load_indexed_native
from native_routing_edits import apply_moves, test_receipt
from pygarment.meshgen.boxmeshgen import BoxMesh
from rank_endpoint_history import rank_repairs
from sewable.gen.schema import text_to_pattern
from test_frozen_seam_memory import evaluate_view, parsed, read_view, sha, write_records
from trace_draped_seams import directed, labeled_curves


def assemble(spec, resolution):
    mesh = BoxMesh(str(spec), resolution)
    mesh.load()
    points = np.ascontiguousarray(mesh.vertices, dtype=np.float64) * 10.
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    if faces.max() >= len(points) or faces.min() < 0 or not np.isfinite(points).all():
        raise ValueError("Invalid assembly")
    labels = [",".join(s) if isinstance(s, list) else s for s in mesh.stitch_segmentation]
    return (points, faces), labeled_curves(points, faces, points, labels)


def distances(mesh, release, reference, ids):
    surface, lines = mesh
    out = {}
    for i in ids:
        if i in lines and i in reference:
            x, y = lines[i], reference[i]
            out[i] = (directed(x, y)["mean_mm"] + directed(y, x)["mean_mm"]) / 2
    surface_mm = (surface_distance(surface, release, 4096, 323)["mean_mm"]
                  + surface_distance(release, surface, 4096, 324)["mean_mm"]) / 2
    return dict(curves=out, release_surface_mm=surface_mm)


def run(root, dataset, out, retain_native=False, vertex_checks=False):
    cm, cp = read_view(root / "pred_clean", 128)
    dm, dp = read_view(root / "pred_sparse", 128)
    if any(cm[k] != dm[k] for k in ("ids", "revision", "config_sha256", "adapter_sha256")):
        raise ValueError("Unmatched frozen views")
    out.mkdir(parents=True, exist_ok=False)
    selected, summary = [], []
    with Path(cm["records"]).open() as clean, Path(dm["records"]).open() as damage:
        for idx, rid in enumerate(cm["ids"]):
            cr, dr = json.loads(next(clean)), json.loads(next(damage))
            if not (rid == cr["id"] == dr["id"]) or cr["design_id"] != dr["design_id"]:
                raise ValueError("Record order changed")
            history = write_records(oriented_lengths(json.loads(cr["geometry_text"])), parsed(cp[idx]))
            arms = evaluate_view(oriented_lengths(json.loads(dr["geometry_text"])), parsed(dp[idx]), history)
            flagged = {k for k, (op, flag) in arms["geometry_mod"].items() if op[0] == "gather" and flag}
            if flagged:
                selected.append((idx, rid, cr, dr, dp[idx], history, arms, flagged))
            if len(selected) == 4:
                break
    if len(selected) != 4 or selected[0][0] != 0:
        raise ValueError("Unexpected outcome-blind roster")
    protocol = dict(ids=[r[1] for r in selected], source=sha(Path(__file__)), retain_native=retain_native,
                    predictions=[sha(root / d / "raw.jsonl") for d in ("pred_clean", "pred_sparse")])
    if vertex_checks:
        protocol["vertex_checks"] = sha(Path(__file__).with_name("test_vertex_check_records.py"))
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    for idx, rid, cr, dr, pred, history, arms, flagged in selected:
        batch, body, sid = rid.split(":")[0].split("__")
        folder = dataset / batch / body / sid
        dest = out / f"position_{idx+1}.json"
        spec = folder / (sid + "_specification.json")
        release = folder / (sid + "_boxmesh.ply")
        config = folder.parent / ("dataset_properties_" + body + ".yaml")
        with config.open() as stream:
            resolution = yaml.safe_load(stream)["sim"]["config"]["resolution_scale"]
        native = json.loads(spec.read_text())
        if native["properties"]["units_in_meter"] != 100:
            raise ValueError("Expected native centimetres")
        _, indexed = load_indexed_native(native)
        ids = {i for i, s in indexed.items() if pair(s.a, s.b) in flagged}
        if len(ids) != len(flagged):
            raise ValueError("Native stitch correspondence changed")
        released = read_surface(release, 10.)
        target = assemble(spec, resolution)
        results = {}
        for name, mesh in (("native", target), ("native_repeat", assemble(spec, resolution))):
            results[name] = distances(mesh, released, target[1], ids)
        incoming, _, _ = text_to_pattern(pred["text"], geometry_text=dr["geometry_text"])
        source, _, _ = text_to_pattern(cp[idx]["text"], geometry_text=cr["geometry_text"])
        if vertex_checks:
            from test_vertex_check_records import correct_imported_vertices
            plain = text_to_pattern("{}", geometry_text=dr["geometry_text"])[0]
            prior = text_to_pattern("{}", geometry_text=cr["geometry_text"])[0]
            patterns = {mode: correct_imported_vertices(prior, plain, mode)[0]
                        for mode in ("global2", "global3", "panel2", "panel3", "full_vertices")}
            incoming, source = plain, prior
        else:
            patterns = rank_repairs(incoming, arms, history)
        patterns.update(clean=source, raw=incoming)
        receipt = test_receipt(native, cr, dr) if retain_native else None
        cached = {}
        actions = ("global2", "global3", "panel2", "panel3", "full_vertices") if vertex_checks else (
            "fixed", "four_guarded", "current_labels", "all_marks")
        for arm in ("clean", "raw", *actions):
            if retain_native:
                variant, error = (native, 0.) if arm == "clean" else apply_moves(receipt, incoming, patterns[arm])
            else:
                variant, error = native_edges(native, patterns[arm])
            with tempfile.TemporaryDirectory(dir=out) as temporary:
                path = Path(temporary) / spec.name
                path.write_text(json.dumps(variant))
                identity = sha(path)
                if identity not in cached:
                    cached[identity] = distances(assemble(path, resolution), released, target[1], ids)
                results[arm] = dict(cached[identity], export_error_mm=error, spec_sha256=identity)
        common = set(ids).intersection(*(r["curves"] for r in results.values()))
        for arm, result in results.items():
            summary.append(dict(position=idx+1, arm=arm, flagged=len(ids), matched=len(common),
                                local_curve_mm=np.mean([result["curves"][j] for j in common]) if common else "",
                                release_surface_mm=result["release_surface_mm"]))
        dest.write_text(json.dumps(dict(position=idx+1, original=sha(spec), release=sha(release),
                                      config=sha(config), stitches=sorted(ids), arms=results), indent=2))
        print(idx+1, len(common), flush=True)
    with (out / "aggregate.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "dataset", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--retain-native", action="store_true")
    cli.add_argument("--vertex-checks", action="store_true",
                     help="Apply coordinate check records to the full-precision received CAD.")
    args = cli.parse_args()
    run(args.root, args.dataset, args.out, args.retain_native or args.vertex_checks, args.vertex_checks)
