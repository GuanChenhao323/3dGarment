"""Estimate a sleeve gather coefficient from an unmarked drape and two simulated actions."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import igl
import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from compare_drape_surfaces import read_surface
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from run_paired_drape import compute
from scipy.spatial import cKDTree
from score_cap_local_surfaces import case_geometry

from sewable.harvest.reinstantiate import _plain

INTERIOR = (1.05, 1.10, 1.15)


def field(probes, mesh):
    squared, _, _ = igl.point_mesh_squared_distance(probes, *mesh)
    return np.minimum(50.0, np.sqrt(np.maximum(0.0, squared)))


def estimate(first, last, observed):
    change = last - first
    scale = change @ change
    if scale <= 1e-9:
        return None
    t = float(np.clip(((observed - first) @ change) / scale, 0, 1))
    d0, d1 = (float(np.mean((observed - v) ** 2)) for v in (first, last))
    return {
        "projected": 1 + 0.2 * t,
        "nearest": None if d0 == d1 else (1.0 if d0 < d1 else 1.2),
        "midpoint": 1.1,
    }


def native_spec(gid, source, factor, *, multiplier=1., length_multiplier=1., skirt_multiplier=1., cuff_limit_fraction=None):
    sid = gid.split("__")[-1]
    design = yaml.safe_load((source / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    if skirt_multiplier != 1.:
        design["skirt"]["ruffle"]["v"] *= skirt_multiplier
    if factor is not None or multiplier != 1.:
        for part in (design, design["left"]):
            leaf = part["sleeve"]["connect_ruffle"]
            leaf["v"] = (leaf["v"] if factor is None else factor) * multiplier
    if length_multiplier != 1.:
        effective = [design]
        if design["left"]["enable_asym"]["v"]:
            effective.append(design["left"])
        for part in effective:
            part["sleeve"]["length"]["v"] *= length_multiplier
    if cuff_limit_fraction is not None:
        if design["left"]["enable_asym"]["v"]:
            raise ValueError("Cuff limit intervention requires symmetric sleeves")
        leaf = design["sleeve"]["cuff"]["cuff_len"]
        if not leaf["range"][0] <= cuff_limit_fraction <= leaf["range"][1]:
            raise ValueError("Cuff limit outside declared range")
        leaf["v"] = cuff_limit_fraction
    return draft_design(gid, source, design)


def draft_design(gid, source, design, *, body_file=None):
    """Execute an explicit parameter dictionary with the registered per-design seed."""
    sid = gid.split("__")[-1]
    seed = int(hashlib.sha256(gid.encode()).hexdigest()[:8], 16)
    np.random.seed(seed)
    random.seed(seed)
    body = BodyParameters(str(body_file if body_file is not None else source / (sid + "_body_measurements.yaml")))
    return _plain(MetaGarment(sid, body, design).assembly().spec)


def registered_spec(path, draft, *, create=False):
    """Allow unordered native stitch enumeration; retain the registered solver input verbatim."""
    if create and not path.exists():
        record_json(path, draft)
    saved = read(path)
    if saved != draft:
        def ordered(spec):
            pattern = spec["pattern"]
            stitches = sorted(pattern["stitches"], key=lambda s: json.dumps(s, sort_keys=True))
            return {**spec, "pattern": {**pattern, "stitches": stitches}}

        if ordered(saved) != ordered(draft):
            raise ValueError(f"Native draft changed beyond stitch list order at {path}")
    return saved


def targets(a, gid, meshes):
    for ratio, name in ((1.0, "plain"), (1.2, "gather")):
        for i in range(2):
            yield ratio, i, meshes.get(name + str(i))
    if not a.interior:
        return
    batch, body, sid = gid.split("__")
    source = a.dataset / batch / body / sid
    name = sid + "_specification.json"
    for ratio, arm in ((1.0, "plain"), (1.2, "gather")):
        registered_spec(a.references / sid / arm / name, native_spec(gid, source, ratio))
    for ratio in INTERIOR:
        folder = a.out / "targets" / sid / f"{ratio:.2f}"
        folder.mkdir(parents=True, exist_ok=True)
        spec = folder / name
        registered_spec(spec, native_spec(gid, source, ratio), create=True)
        for i in range(2):
            trial = folder / str(i)
            protocol = {
                "id": gid,
                "ratio": ratio,
                "repeat": i,
                "spec": digest(spec),
                "config": digest(a.config),
                "texture": digest(a.texture),
            }
            f = trial / "result.json"
            if not f.exists():
                r = compute(spec, source / (sid + "_sim.ply"), trial, a)
                record_json(f, {"protocol": protocol, **r})
            r = read(f)
            if r["protocol"] != protocol:
                raise ValueError("Different target realization")
            yield (
                ratio,
                i,
                None
                if r.get("failure")
                else read_surface(Path(r["drape"]["final_mesh"]), 10),
            )


def candidate_fields(meshes, points, sites):
    bases = {}
    for j in range(2):
        arms = ["repair" + str(j), "keep" + str(j)]
        if not all(k in sites for k in arms):
            continue
        region = cKDTree(np.concatenate([sites[k] for k in arms]))
        anchors = np.concatenate(
            [points[k][region.query(points[k])[0] <= 50][::4] for k in arms]
        )
        if not len(anchors):
            continue
        offsets = np.vstack((np.zeros(3), 10 * np.eye(3), -10 * np.eye(3)))
        probes = (anchors[:, None, :] + offsets).reshape(-1, 3)
        bases[j] = (probes, *(field(probes, meshes[k]) for k in arms))
    return bases


def score(a, gid, item):
    meshes, points, sites, _, _ = case_geometry(a, gid, item)
    bases = candidate_fields(meshes, points, sites)
    predictions = {}
    for ratio, i, mesh in targets(a, gid, meshes):
        for j, (probes, first, last) in bases.items():
            if mesh is not None:
                predictions[f"{ratio:.2f}/{i}/{j}"] = estimate(
                    first, last, field(probes, mesh)
                )
    return {"id": gid, "predictions": predictions}


def summarize(cases, ratios, methods=("projected", "nearest", "midpoint")):
    out = {}
    for method in methods:
        errors, complete = [], 0
        for case in cases:
            local = []
            for r in ratios:
                for i in range(2):
                    for j in range(2):
                        pred = case["predictions"].get(f"{r:.2f}/{i}/{j}") or {}
                        v = pred.get(method)
                        if v is not None:
                            local.append(abs(r - v))
            complete += len(local) == 4 * len(ratios) and max(local) <= 0.025 + 1e-10
            errors.extend(local)
        out[method] = {
            "evaluated": len(errors),
            "mae": float(np.mean(errors)) if errors else None,
            "within_0.025": sum(e <= 0.025 + 1e-10 for e in errors),
            "all_repeats": complete,
        }
    return out


def run(a):
    views = read(a.images / "summary.json")
    protocol = read(a.images / "protocol.json")
    if [protocol[k] for k in ("reference", "candidate", "config")] != [
        digest(a.references / "summary.json"),
        digest(a.candidates / "summary.json"),
        digest(a.config),
    ]:
        raise ValueError("Incompatible endpoint simulation")
    ids = sorted(views, key=lambda k: hashlib.sha256(k.encode()).digest())
    after = getattr(a, "after_roster", None)
    if after:
        prior = read(after)
        if not a.interior or prior["images"] != digest(a.images / "summary.json") or prior["cases"] != ids[:4]:
            raise ValueError("Expected the registered first four designs of this same observation cohort")
        ids = ids[4:]
        if len(ids) < 4:
            raise ValueError("Not enough unused designs for a second four-design cohort")
    if a.interior:
        ids = ids[:4]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "cases": ids,
            "images": digest(a.images / "summary.json"),
            "support": digest(Path(__file__).with_name("score_cap_local_surfaces.py")),
            "ratios": list(INTERIOR) if a.interior else [],
            "config": digest(a.config),
            "texture": digest(a.texture),
            "tolerance": 0.025,
            **({"after_roster": digest(after), "selection": "next four designs in original hash order",
                "downstream": "executable midpoint versus executable endpoints; both CAD tasks at 1.05 and 1.15, pooled libraries"} if after else {}),
        },
    )
    if a.prepare_only:
        return
    cases = []
    for gid in ids:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, score(a, gid, views[gid]))
        row = read(f)
        if row["id"] != gid:
            raise ValueError("Different stored garment")
        cases.append(row)
    summary = {"garments": len(cases), "endpoints": summarize(cases, (1.0, 1.2))}
    if a.interior:
        summary["interior"] = summarize(cases, INTERIOR)
        summary["per_ratio"] = {str(r): summarize(cases, [r]) for r in INTERIOR}
    record_json(a.out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "images",
        "references",
        "candidates",
        "dataset",
        "config",
        "texture",
        "system-dir",
        "out",
    ):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--interior", action="store_true")
    p.add_argument("--after-roster", type=Path, help="Evaluate the next four designs after the registered initial interior cohort")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    a.infer_joins = a.idle_card = True
    run(a)
