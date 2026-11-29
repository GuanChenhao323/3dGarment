"""Simulate the registered candidate actions and native design targets on each paired avatar."""

import argparse
import hashlib
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from compare_drape_surfaces import read_surface, sample_points
from edit_matched_cap_intents import trial as edit_trial
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from retrieve_cap_repair_from_drape import candidates
from run_paired_drape import compute
from scipy.spatial import cKDTree
from score_cap_local_surfaces import cap_sites, changed_stitches
from test_sleeve_span_edits import trial as span_trial
from test_visible_cap_scan import decision, distances


def score(meshes, sites, gid):
    margins = {}
    for h in ("plain", "gather"):
        for i in (0, 1):
            k = h + str(i)
            if k not in meshes:
                continue
            seed = int.from_bytes(
                hashlib.sha256((gid + "/" + k).encode()).digest()[:4], "big"
            )
            obs = sample_points(meshes[k], 2000, seed)
            for j in (0, 1):
                rep, keep = "repair" + str(j), "keep" + str(j)
                if not all(u in sites for u in (rep, keep)):
                    continue
                near = cKDTree(np.vstack((sites[rep], sites[keep]))).query(obs)[0] <= 50
                diff = distances(obs, meshes[rep]) - distances(obs, meshes[keep])
                margins[f"{k}_vs_{j}"] = {
                    "global": float(diff.mean()),
                    "local": float(diff[near].mean()) if near.any() else None,
                }
    return margins


def trial(a, gid, registered):
    batch, _, sid = gid.split("__")
    folder = a.dataset / batch / "random_body" / sid
    transfer = read(a.body_cad / (sid + ".json"))
    if transfer["id"] != gid:
        raise ValueError("Different body pair")
    if "excluded" in transfer or transfer["bodies"]["random_body"]["excluded"]:
        return {
            "id": gid,
            "excluded": transfer.get("excluded")
            or transfer["bodies"]["random_body"]["excluded"],
        }
    row = transfer["bodies"]["random_body"]
    bp = folder / (sid + "_body_measurements.yaml")
    body = yaml.safe_load(bp.read_text())["body"]["body_sample"]
    info = read(a.colliders / (body + ".json"))
    if (
        registered["sha"] != digest(bp)
        or row["row"]["inputs"]
        != [digest(folder / (sid + "_design_params.yaml")), digest(bp)]
        or registered["measurements"] != str(bp)
    ):
        raise ValueError("Different native drafting measurements")
    base = a.out / sid
    specs = {
        k: native_spec(gid, folder, r) for k, r in (("plain", 1.0), ("gather", 1.2))
    }
    specs.update(candidates(specs["gather"])[0])
    paths = {}
    for label, spec in specs.items():
        target = base / label / (sid + "_specification.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        record_json(target, spec)
        paths[label] = target
    joins = changed_stitches(paths["keep"], paths["repair"])
    args = SimpleNamespace(
        config=a.config,
        texture=a.texture,
        system_dir=a.system_dir,
        idle_card=True,
        body_collider=a.colliders / (body + ".json"),
        body_measurements=bp,
    )
    meshes, sites, quality = {}, {}, {}
    for label, path in paths.items():
        for i in (0, 1):
            dest = path.parent / str(i)
            f = dest / "result.json"
            proto = {
                "id": row["row"]["id"],
                "repeat": i,
                "body": info["ply_sha256"],
                "spec": digest(path),
                "config": digest(a.config),
            }
            if not f.exists():
                result = compute(path, folder / (sid + "_sim.ply"), dest, args)
                record_json(f, {"protocol": proto, **result})
            saved = read(f)
            if saved["protocol"] != proto:
                raise ValueError("Different saved paired-body simulation")
            k = label + str(i)
            if saved.get("failure"):
                quality[k] = {"failure": saved["failure"]}
                if a.smoke:
                    raise RuntimeError(f"Paired-body smoke failed: {dest / 'solver.log'}")
                continue
            drape = saved["drape"]
            if drape["body_collider_sha256"] != info["ply_sha256"] or drape[
                "body_measurements_sha256"
            ] != digest(bp):
                raise ValueError("Unverified simulated body")
            mesh = Path(drape["final_mesh"])
            if a.smoke:
                read_surface(mesh, 10)
                return
            quality[k] = {
                p: drape[p] for p in ("static", "self_collisions", "body_collisions")
            }
            quality[k]["mesh"] = digest(mesh)
            meshes[k] = read_surface(mesh, 10)
            if label in ("keep", "repair") and joins:
                sites[k] = cap_sites(mesh, sid, path, joins)[0]
    margins = score(meshes, sites, gid)
    pred = row["decisions"]
    old = edit_trial(row["row"], read(a.model), pred["logistic"], a.dataset)
    pairs = list(product((0, 1), repeat=2))
    cad = span_trial(
        row["row"],
        old,
        pred,
        a.dataset,
        {f"pair{x}{y}": [x, y] for x, y in pairs},
        chain=True,
    )
    if any(cad[m + "/guarded_chain"] != row["outcomes"][m] for m in row["outcomes"]):
        raise ValueError("Paired-body CAD control changed")
    methods = {}
    for m in ("global", "local"):
        correct, joint = 0, []
        for i, j in pairs:
            actions = [
                decision(margins.get(f"{h}{i}_vs_{j}", {}).get(m))
                for h in ("gather", "plain")
            ]
            correct += int(actions[0] == 1) + int(actions[1] == 0)
            joint.append(
                None not in actions
                and bool(cad[f"pair{actions[0]}{actions[1]}/guarded_chain"]["joint"])
            )
        methods[m] = {"correct": correct, "intent": correct == 8, "cad": all(joint)}
    return {
        "id": gid,
        "body": body,
        "joins": sorted(joins),
        "quality": quality,
        "margins": margins,
        "methods": methods,
    }


def run(a):
    reg = read(a.colliders / "protocol.json")
    ids = sorted(
        read(a.registration)["cases"], key=lambda s: hashlib.sha256(s.encode()).digest()
    )[:4]
    if reg["registrations"].get(str(a.registration)) != digest(a.registration):
        raise ValueError("Collider subset was not registered for this cohort")
    sources = {r["donor"]: r for members in reg["bodies"].values() for r in members}
    if not set(ids) <= sources.keys():
        raise ValueError("Missing previously registered body")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "ids": ids,
            "config": digest(a.config),
            "texture": digest(a.texture),
            "model": digest(a.model),
            "selection": digest(a.colliders / "protocol.json"),
            "runner": digest(Path(__file__).with_name("run_paired_drape.py")),
            "backend": digest(
                Path(__file__).with_name("simulate_garmentcode_control.py")
            ),
            "primary": "2,000 area-weighted unmarked target points, distance to known candidate surfaces within a common 50 mm sleeve neighborhood",
        },
    )
    if a.prepare_only:
        return
    from pygarment.meshgen.garment import Cloth

    if a.smoke:
        if trial(a, ids[0], sources[ids[0]]) is not None:
            raise ValueError("First registered target was excluded before the solver smoke")
        return
    counts = {m: {"correct": 0, "intent": 0, "cad": 0} for m in ("global", "local")}
    for gid in ids[: a.limit]:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, trial(a, gid, sources[gid]))
        rec = read(f)
        if rec["id"] != gid:
            raise ValueError("Different saved garment")
        for m, out in rec.get("methods", {}).items():
            for k, v in out.items():
                counts[m][k] += v
    if a.limit is None or a.limit >= len(ids):
        record_json(a.out / "summary.json", {"registered": len(ids), "methods": counts})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "colliders",
        "registration",
        "body-cad",
        "dataset",
        "config",
        "texture",
        "system-dir",
        "model",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Verify the first registered target through meshing and simulation")
    p.add_argument("--limit", type=int)
    run(p.parse_args())
