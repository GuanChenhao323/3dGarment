"""Compare two sources of the very same upper-anchor fault using independent draped observations."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import yaml
from compare_drape_surfaces import read_surface, sample_points
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_anchor_ambiguity import max_difference, replay_difference
from probe_program_cap_ambiguity import canonical
from run_paired_drape import compute
from scipy.spatial import cKDTree
from score_cap_local_surfaces import cap_sites
from select_native_cap_anchor import family
from sewable.core.pattern import load_garmentcode
from test_cap_placement_recovery import propose
from test_visible_cap_scan import distances
from transfer_sleeve_witnesses import cap_edges


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    sid = a.id.split("__")[-1]
    folder = a.dataset.joinpath(*a.id.split("__"))
    f = folder / (sid + "_specification.json")
    release = folder / (sid + "_sim.ply")
    rec = read(a.witness / (sid + ".json"))
    if rec["id"] != a.id or rec["source"] != digest(f) or not rec["rows"]["1"]["witness"]:
        raise ValueError("Expected a certified same-anchor source pair")
    source = read(f)
    native = load_garmentcode(source)
    caps = list(cap_edges(canonical(native)).values())
    observed = family(native, caps, 1.2, [1])[1]
    cuts, _, methods = propose(observed, distal_branch=not a.use_release_cut, cubic_guides=a.cubic_candidate)
    if a.cubic_candidate:
        native_key, estimate = "cubic", cuts[methods["cubic_guides"]]
    elif a.use_release_cut:
        native_key, estimate = "released_cut", native
    else:
        native_key, estimate = "distal", cuts[2]
    choices = {native_key: estimate, "fallback": cuts[1]}
    record_json(a.out / "protocol.json", {"id": a.id, "witness": digest(a.witness / (sid + ".json")),
                "source": digest(Path(__file__)), "observation": digest(release),
                "nominal": digest(a.config), "n_points": 2000, "support_mm": 50,
                "supplied_native_cut": a.use_release_cut,
                "native_candidate": native_key,
                "primary": "select the released source in both repeats",
                "reciprocal": "also recover either source when its opposite simulator repeat supplies the target"})
    cfg = yaml.safe_load(a.config.read_text())
    published = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")
    cfg["sim"]["config"]["material"]["garment_edge_ke"] = published["material"]["garment_edge_ke"]
    if cfg["sim"]["config"] != published:
        raise ValueError("Unexpected release simulation settings")
    a.config = a.out / "release_material.yaml"
    if not a.config.exists():
        with a.config.open("x") as stream:
            yaml.safe_dump(cfg, stream)
    if yaml.safe_load(a.config.read_text()) != cfg:
        raise ValueError("Another material is already stored")
    specs, files, sites, quality, flat = {}, {}, {}, {}, {}
    for key, candidate in choices.items():
        dest = a.out / key
        dest.mkdir(exist_ok=True)
        spec = dest / f.name
        record_json(spec, native_edges(source, candidate)[0])
        q = load_garmentcode(read(spec))
        replay = family(q, caps, 1.2, [1])[1]
        replay_error = replay_difference(replay, observed)
        printed_equal = canonical(replay) == canonical(observed)
        approximate = key == "cubic"
        if replay_error >= (3 if approximate else 1e-6) or (not approximate and not printed_equal):
            raise ValueError("Candidate failed same-operator replay after serialization")
        specs[key] = spec
        error = max_difference(native, q)
        flat[key] = {"replay_mm": replay_error, "native_error_mm": error, "printed_equal": printed_equal}
        if (key == native_key and error >= (3 if approximate else 1e-6)) or (key == "fallback" and
            abs(error - rec["rows"]["1"]["separation_mm"]) >= 1e-6):
            raise ValueError("Candidate identities changed")
    for j in range(2):
        for key, spec in specs.items():
            dest = spec.parent / str(j)
            f_result = dest / "result.json"
            protocol = {"spec": digest(spec), "config": digest(a.config), "repeat": j}
            if not f_result.exists():
                if key == "fallback" and a.reuse_fallback:
                    original = a.reuse_fallback / key / str(j) / "result.json"
                    saved = read(original)
                    if saved["protocol"] != protocol:
                        raise ValueError("Archived fallback has different simulation inputs")
                    dest.mkdir(parents=True, exist_ok=True)
                    record_json(f_result, {**saved, "replayed_from": digest(original)})
                else:
                    record_json(f_result, {"protocol": protocol, **compute(spec, None, dest, a)})
            r = read(f_result)
            if r["protocol"] != protocol:
                raise ValueError("Different simulation stored")
            if r.get("failure"):
                quality[f"{key}{j}"] = {"failure": r["failure"]}
                continue
            d = r["drape"]
            mesh = Path(d["final_mesh"])
            files[key,j] = mesh
            sites[key,j] = cap_sites(mesh, sid, spec)[0]
            quality[f"{key}{j}"] = {k:d[k] for k in ("static", "body_collisions", "self_collisions")}
    rows = {}
    for j in range(2):
        for target, truth, mesh in (("release", native_key, release), (native_key, native_key, files.get((native_key, 1-j))),
                                    ("fallback", "fallback", files.get(("fallback", 1-j)))):
            row = rows[f"{target}/{j}"] = {"truth": truth, "correct": False}
            if mesh is None or any((k,j) not in files for k in specs):
                row["missing"] = True
                continue
            if any(digest(mesh) == digest(files[k,j]) for k in specs):
                row["duplicate"] = True
                continue
            seed = int.from_bytes(hashlib.sha256(f"{a.id}/{target}".encode()).digest()[:4], "big")
            pts = sample_points(read_surface(mesh, 10), 2000, seed)
            near = cKDTree(np.vstack([sites[k,j] for k in specs])).query(pts)[0] <= 50
            row["n_local"] = int(near.sum())
            if near.any():
                ds = {k:distances(pts, read_surface(files[k,j], 10)) for k in specs}
                diff = ds["fallback"] - ds[native_key]
                margin = float(diff[near].mean())
                row.update(local_mm=margin, global_mm=float(diff.mean()),
                           correct=bool(margin != 0 and (margin > 0) == (truth == native_key)))
    record_json(a.out / "summary.json", {"rows": rows, "quality": quality, "flat": flat})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "witness", "config", "texture", "system-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--id", required=True)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--use-release-cut", action="store_true",
                        help="Supply the first candidate from the native release as a diagnostic upper bound.")
    choice.add_argument("--cubic-candidate", action="store_true",
                        help="Use the selected control-point estimate and test its approximate native geometry.")
    parser.add_argument("--reuse-fallback", type=Path)
    args = parser.parse_args()
    args.idle_card = True
    run(args)
