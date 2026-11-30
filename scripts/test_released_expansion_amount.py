"""Use a released drape to estimate hidden geometric damage on an intentionally gathered cut."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from scipy.spatial import cKDTree
from compare_drape_surfaces import read_surface, sample_points
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import field, registered_spec
from export_repair_spec import NonrepresentableBezier, native_edges
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import save
from run_paired_drape import compute
from score_cap_local_surfaces import cap_sites
from select_native_cap_anchor import family
from sewable.core.pattern import load_garmentcode
from test_three_sleeve_actions import measure
from test_unknown_cap_expansion import infer, segment_pairs
from transfer_sleeve_witnesses import cap_edges


def inverse(spec, caps, amount, anchor):
    if amount == 0.:
        return spec
    cut = family(load_garmentcode(spec), caps, 1 / (1 + amount), (anchor,))[anchor]
    return native_edges(spec, cut)[0]


def fit(first, last, obs, fixed=None):
    axis = last - first
    energy = axis @ axis
    w = 0. if energy <= 1e-9 else float(np.clip((obs - first) @ axis / energy, 0., 1.))
    if fixed is not None:
        w = fixed / .35
    return float(np.mean(np.square(obs - first - w * axis))), .35 * w


def run(args):
    for gid in read(args.registration)["cases"]:
        folder = args.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        filename = sid + "_specification.json"
        source = read(folder / filename)
        native = load_garmentcode(source)
        caps = list(cap_edges(canonical(native)).values())
        if segment_pairs(native, caps):
            break
    else:
        raise ValueError("No subdivided sleeve opening")
    released = folder / (sid + "_sim.ply")
    material = yaml.safe_load(args.config.read_text())
    archived = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")
    material["sim"]["config"]["material"]["garment_edge_ke"] = archived["material"]["garment_edge_ke"]
    if material["sim"]["config"] != archived:
        raise ValueError("Release differs beyond bending stiffness")
    config = args.out / "material.yaml"
    save(config, material)
    save(args.out / "protocol.json", {"id": gid, "roster": digest(args.registration), "script": digest(Path(__file__)),
         "source": digest(folder / filename), "release": digest(released), "material": digest(config),
         "texture": digest(args.texture), "selection": "first registered design with a subdivided opening",
         "observation": "same independent unlabelled released surface for intact and 17 percent midpoint damage",
         "given": "native stitch correspondence and matched release material; damage magnitude and anchor hidden",
         "candidates": "retain or undo 35 percent about midpoint or upper anchor; interpolate the two field directions",
         "primary": "all four repair outputs (two conditions and two independent solver libraries) pass native outline, caps and protected joins",
         "controls": "retain, fixed 20 percent with inferred anchor, flat segment estimator, supplied amount and anchor"})
    setup = SimpleNamespace(config=config, texture=args.texture, system_dir=args.system_dir, idle_card=True)
    seed = int.from_bytes(hashlib.sha256((gid + "/amount").encode()).digest()[:4], "big")
    obsmesh = read_surface(released, 10) if not args.prepare_only else None
    rows = {}
    for condition, truth in (("clean", 0.), ("damaged", .17)):
        incoming = source if not truth else native_edges(source, family(native, caps, 1 + truth, (0,))[0])[0]
        specs = {"keep": incoming, "mid": inverse(incoming, caps, .35, 0), "upper": inverse(incoming, caps, .35, 1)}
        paths = {}
        for arm, spec in specs.items():
            path = args.out / condition / arm / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            registered_spec(path, spec, create=True)
            paths[arm] = path
        if args.prepare_only:
            continue
        observed = load_garmentcode(incoming)
        flat, _ = infer(observed, caps, segment_pairs(observed, caps))
        for repeat in range(2):
            meshes = {}
            for arm, path in paths.items():
                result = path.parent / str(repeat) / "result.json"
                stamp = {"cut": digest(path), "material": digest(config), "texture": digest(args.texture), "repeat": repeat}
                if not result.exists():
                    save(result, {"protocol": stamp, **compute(path, None, result.parent, setup)})
                r = read(result)
                if r["protocol"] != stamp:
                    raise ValueError("Changed simulation")
                if not r.get("failure"):
                    meshes[arm] = Path(r["drape"]["final_mesh"])
            key = f"{condition}/{repeat}"
            row = rows[key] = {"missing_surfaces": sorted(specs.keys() - meshes.keys())}
            estimates = {"keep": (0., 0), "flat": (flat[1]-1., flat[2]), "supplied": (truth, 0)}
            if len(meshes) == 3:
                keep = read_surface(meshes["keep"], 10)
                points = sample_points(keep, 20000, seed)
                sites, _ = cap_sites(meshes["keep"], sid, paths["keep"])
                near = points[cKDTree(sites).query(points)[0] <= 50][::4]
                if not len(near):
                    raise ValueError("Empty candidate cap neighborhood")
                offsets = np.vstack((np.zeros(3), 10*np.eye(3), -10*np.eye(3)))
                probes = (near[:, None, :] + offsets).reshape(-1, 3)
                first, obs = field(probes, keep), field(probes, obsmesh)
                ends = [field(probes, read_surface(meshes[s], 10)) for s in ("mid", "upper")]
                for method, fixed in (("released", None), ("fixed20", .2)):
                    solutions = [(*fit(first, v, obs, fixed), i) for i, v in enumerate(ends)]
                    _, amount, anchor = min(solutions)
                    estimates[method] = (amount, anchor)
                    row[method + "_fits"] = solutions
            for name, (amount, anchor) in estimates.items():
                grade = row[name] = {"amount": amount, "anchor": anchor, "pass": False}
                try:
                    candidate = inverse(incoming, caps, amount, anchor)
                except NonrepresentableBezier as exc:
                    grade["failure"] = str(exc)
                    continue
                boundary = max_difference(load_garmentcode(candidate), native)
                checks = measure(candidate, native, 1.)
                grade.update(checks, boundary_mm=boundary)
                grade["pass"] = bool(boundary <= 3. and checks["cap_and_joins"])
    if rows:
        save(args.out / "summary.json", {"id": gid, "rows": rows, "passes": {
             name: sum(r.get(name, {}).get("pass", False) for r in rows.values())
             for name in ("released", "fixed20", "flat", "keep", "supplied")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("registration", "dataset", "config", "system-dir", "texture", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
