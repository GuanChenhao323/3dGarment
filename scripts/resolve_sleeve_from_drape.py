"""Resolve keep versus equalize from registered cloth points and emit the repaired and edited paper patterns."""

import argparse
import fcntl
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import yaml
from anchor_cap_repairs import anchored, select_span_candidate
from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import decode, read
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from probe_program_cap_ambiguity import canonical
from project_cap_neighbors import project_neighbors
from retrieve_cap_repair_from_drape import candidates
from run_paired_drape import compute
from scipy.spatial import cKDTree
from score_cap_local_surfaces import cap_sites, changed_stitches
from sewable.core.pattern import load_garmentcode
from test_visible_cap_scan import distances
from transfer_sleeve_witnesses import cap_edges


def save(path, value):
    """Publish a finished JSON file atomically; existing experiment inputs are immutable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            try:
                os.link(temp, path)
            except FileExistsError:
                if read(path) != value:
                    raise ValueError(f"Output already contains a different experiment: {path}")
        finally:
            temp.unlink(missing_ok=True)


def candidate_mesh(a, action, spec, cache):
    if cache is None:
        protocol = {"spec_sha256": digest(spec), "config_sha256": digest(a.config),
                    "texture_sha256": digest(a.texture), "system": str(a.system_dir.resolve())}
        dest = spec.parent / "simulation"
        save(dest / "input.json", protocol)
        cache = dest / "result.json"
        if not cache.exists():
            r = compute(spec, None, dest, a)
            if r.get("failure"):
                raise RuntimeError(f"{action} simulation failed: {r['failure']}. See {dest / 'solver.log'}")
            save(cache, {"protocol": protocol, **r})
    r = read(cache)
    if r.get("failure") or r["protocol"]["spec_sha256"] != digest(spec):
        raise ValueError(f"The {action} simulation does not match this action pattern")
    return r, cache


def emit_edits(source, raw, caps, arm, keep, factor):
    def place(lengths):
        variants = [anchored(raw, caps, True, True, span=s, target_lengths=lengths)
                    for s in ((arm, True, True), (None, False), None)]
        return project_neighbors(raw, select_span_candidate(raw, caps, variants), caps)

    repaired = raw if keep else place(None)
    lengths = {s: factor * raw.edge(s if keep else t).length() for s,t in caps}
    edited = repaired if factor == 1 else place(lengths)
    return native_edges(source, repaired)[0], native_edges(source, edited)[0]


def cad_outputs(source, arm, keep, factor, precision):
    native = load_garmentcode(source)
    raw = native if precision == "native" else decode(native)[0]
    caps = list(cap_edges(canonical(native)).values())
    repaired, edited = emit_edits(source, raw, caps, arm, keep, factor)
    if precision == "native" and keep:
        repaired = source
        if factor == 1:
            edited = source
    return repaired, edited


def run(a):
    suffix = "_specification.json"
    if not a.pattern.name.endswith(suffix):
        raise ValueError(f"Native GarmentCode filenames must end in {suffix}")
    sid = a.pattern.name[:-len(suffix)]
    points = np.load(a.points_mm, allow_pickle=False)
    if (not points.ndim == 2 or points.shape[1] != 3 or not len(points) or
        not np.issubdtype(points.dtype, np.number) or np.iscomplexobj(points) or not np.isfinite(points).all()):
        raise ValueError("Expected a finite N by 3 array of registered cloth points in millimetres")
    if not np.isfinite(a.edit_factor) or a.edit_factor <= 0:
        raise ValueError("The requested fullness multiplier must be positive and finite")
    source = read(a.pattern)
    arm = 10 * yaml.safe_load(a.body_measurements.read_text())["body"]["arm_length"]
    if not np.isfinite(arm) or arm <= 0:
        raise ValueError("Expected a positive native arm length in centimetres")
    specs, _ = candidates(source)
    paths = {}
    for action, spec in specs.items():
        paths[action] = a.work / action / a.pattern.name
        save(paths[action], spec)
    joins = changed_stitches(paths["keep"], paths["repair"])
    records, costs, quality = {}, {}, {}
    region = np.zeros(len(points), bool)
    if joins:
        meshes, sites, configs = {}, [], []
        for name in ("keep", "repair"):
            record, cache = candidate_mesh(a, name, paths[name], getattr(a, name + "_simulation"))
            configs.append(record["protocol"]["config_sha256"])
            d = record["drape"]
            mesh = Path(d["final_mesh"])
            records[name] = {"record": digest(cache), "mesh": digest(mesh), "pattern": digest(paths[name])}
            quality[name] = {k: d[k] for k in ("static", "body_collisions", "self_collisions")}
            meshes[name] = read_surface(mesh, 10)
            sites.append(cap_sites(mesh, sid, paths[name], joins)[0])
        if len(set(configs)) != 1:
            raise ValueError("Candidate simulations used different material configurations")
        region = cKDTree(np.vstack(sites)).query(points)[0] <= 50
        if region.any():
            costs = {name: float(distances(points[region], mesh).mean()) for name, mesh in meshes.items()}
    margin = costs.get("repair", 0.) - costs.get("keep", 0.) if costs else None
    choice = None if margin in (0, None) else ("keep" if margin > 0 else "repair")
    result = {"pattern": digest(a.pattern), "measurements": digest(a.body_measurements),
              "points": digest(a.points_mm), "point_count": len(points), "local_points": int(region.sum()),
              "changed_stitches": sorted(joins), "candidates": records, "quality": quality,
              "local_cost_mm": costs, "repair_minus_keep_mm": margin, "action": choice,
              "edit_factor": a.edit_factor, "coordinates": "millimetre-quantized incoming paper pattern"}
    precision = getattr(a, "cad_precision", "printed")
    identity = {k:result[k] for k in ("pattern", "measurements", "points", "candidates", "edit_factor")}
    if precision == "native":
        identity["cad_precision"] = precision
        result["coordinates"] = "native incoming paper pattern"
    save(a.out / "input.json", identity)
    if choice is not None:
        repaired, edited = cad_outputs(source, arm, choice == "keep", a.edit_factor, precision)
        for name, pattern in (("repair", repaired), ("edit", edited)):
            path = a.out / name / a.pattern.name
            save(path, pattern)
            result[name + "_sha256"] = digest(path)
    save(a.out / "decision.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pattern", "body-measurements", "points-mm", "work", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("keep-simulation", "repair-simulation", "config", "texture", "system-dir"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve())
    parser.add_argument("--edit-factor", type=float, default=1.1)
    parser.add_argument("--cad-precision", choices=("printed","native"), default="printed",
                        help="Apply the selected action to printed coordinates or to the original native cut.")
    args = parser.parse_args()
    if bool(args.keep_simulation) != bool(args.repair_simulation):
        parser.error("Supply both existing candidate simulation records or neither")
    if not args.keep_simulation and not all((args.config, args.texture, args.system_dir)):
        parser.error("Fresh simulations require --config, --texture and --system-dir")
    args.idle_card = True
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / "candidate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(json.dumps(run(args), indent=2))
