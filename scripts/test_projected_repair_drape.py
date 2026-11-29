"""Drape both executed CAD repairs wherever the neighbor projection changes the flat cut."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import yaml
from anchor_cap_repairs import anchored, select_span_candidate
from compare_drape_surfaces import read_surface, sample_points
from edit_matched_cap_intents import decode, read
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import program_twins
from probe_program_cap_ambiguity import canonical
from project_cap_neighbors import project_neighbors
from run_paired_drape import compute
from scipy.spatial import cKDTree
from score_cap_local_surfaces import case_geometry
from score_repair_geometry import samples
from test_visible_cap_scan import distances
from transfer_sleeve_witnesses import cap_edges


def prepare(a, gid, registered):
    sid = gid.split("__")[-1]
    file = sid + "_specification.json"
    folder = a.dataset.joinpath(*gid.split("__"))
    row = read(a.cohort / (sid + ".json"))
    before = read(a.projection / (sid + ".json"))
    if row["id"] != gid or before["id"] != gid:
        raise ValueError("Different repair donor")
    plain, _, gather, _, broken = program_twins(row, a.dataset)
    ref, _ = decode(plain)
    raw, _ = decode(broken)
    target = a.references / sid / "gather" / file
    if digest(target) != registered["gather"]["hash"]:
        raise ValueError("Different incoming cut")
    source = read(target)
    arm = 10 * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())["body"]["arm_length"]
    caps = list(cap_edges(canonical(gather)).values())
    original = select_span_candidate(raw, caps, [
        anchored(raw, caps, True, True, span=s) for s in ((arm, True, True), (None, False), None)
    ])
    projected = project_neighbors(raw, original, caps)
    specs = {}
    for key, pattern in (("original", original), ("projected", projected)):
        error = np.linalg.norm(samples(pattern) - samples(ref), axis=1).mean() / 2
        if not np.isclose(error, before[key]["10"]["repair_mean_mm"], rtol=0, atol=1e-7):
            raise ValueError("Different CAD repair error")
        spec, _ = native_edges(source, pattern)
        specs[key] = spec
    if specs["original"] == specs["projected"]:
        return None
    paths = {}
    for key, item in specs.items():
        folder = a.out / sid / key
        folder.mkdir(parents=True, exist_ok=True)
        paths[key] = folder / file
        record_json(paths[key], item)
    return paths


def trial(a, gid, paths, image):
    sid = gid.split("__")[-1]
    meshes, _, sites, _, _ = case_geometry(a, gid, image)
    quality = {}
    for key, spec in paths.items():
        for i in range(2):
            dest = spec.parent / str(i)
            f = dest / "result.json"
            proto = {"id": gid, "repeat": i, "input": digest(spec), "config": digest(a.config)}
            if not f.exists():
                native = a.dataset.joinpath(*gid.split("__"), sid + "_sim.ply")
                record_json(f, {"protocol": proto, **compute(spec, native, dest, a)})
            saved = read(f)
            if saved["protocol"] != proto:
                raise ValueError("Different repair realization")
            k = key + str(i)
            if saved.get("failure"):
                quality[k] = {"failure": saved["failure"]}
                continue
            d = saved["drape"]
            meshes[k] = read_surface(Path(d["final_mesh"]), 10)
            quality[k] = {n: d[n] for n in ("static", "self_collisions", "body_collisions")}
    costs = {}
    for i in range(2):
        k = "plain" + str(i)
        seed = int.from_bytes(hashlib.sha256((gid + "/" + k).encode()).digest()[:4], "big")
        obs = sample_points(meshes[k], 2000, seed)
        for j in range(2):
            region = cKDTree(np.vstack([sites[arm + str(j)] for arm in ("keep", "repair")]))
            near = region.query(obs)[0] <= 50
            values = {}
            for arm in ("keep", "repair", "original", "projected"):
                label = arm + str(j)
                if label in meshes:
                    ds = distances(obs, meshes[label])
                    values[arm] = {"global_mm": float(ds.mean()),
                                   "local_mm": float(ds[near].mean()) if near.any() else None}
            costs[f"{i}/{j}"] = {"points_in_region": int(near.sum()), "distances": values}
    return {"id": gid, "quality": quality, "costs": costs}


def run(a):
    manifest = read(a.references / "registration.json")
    images = read(a.images / "summary.json")
    if set(images) != set(manifest["cases"]) or digest(a.config) != manifest["config"]:
        raise ValueError("Different simulation registration")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {
        "source": digest(Path(__file__)), "projection": digest(a.projection / "summary.json"),
        "images": digest(a.images / "summary.json"), "config": digest(a.config), "texture": digest(a.texture),
        "selection": "every correctly routed plain-history repair whose printed geometry changes",
        "support": "original candidate seam neighborhoods, 50 mm; 2000 unmarked target points",
    })
    affected = {}
    for gid, registration in manifest["cases"].items():
        specs = prepare(a, gid, registration)
        if specs:
            affected[gid] = specs
    record_json(a.out / "selected.json", {k: {n: digest(p) for n, p in paths.items()}
                                         for k, paths in affected.items()})
    if a.prepare_only:
        return
    for gid, paths in affected.items():
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, trial(a, gid, paths, images[gid]))
    record_json(a.out / "summary.json", {"registered": len(images), "changed": list(affected)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("projection", "images", "references", "candidates", "config", "texture",
              "system-dir", "cohort", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    a.infer_joins = a.idle_card = True
    run(a)
