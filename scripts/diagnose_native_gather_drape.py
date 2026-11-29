"""Separate the repair anchor and the published simulation material on the failed natural-gather case."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from compare_drape_surfaces import read_surface, sample_points
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from repair_cap_placement_pairs import shrink_cap
from run_paired_drape import compute
from scipy.spatial import cKDTree
from score_cap_local_surfaces import cap_sites, changed_stitches
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from test_visible_cap_scan import distances
from transfer_sleeve_witnesses import cap_edges


def simulation_settings(path):
    lines = []
    section = False
    with path.open() as f:
        for line in f:
            if line.rstrip() == "sim:":
                section = True
            elif section:
                if not line.startswith(" ") or line.startswith("  stats:"):
                    break
                lines.append(line)
    return yaml.safe_load("".join(lines))["config"]


def solve(a, gid, material, config, spec, released, parent, i, expected):
    dest = parent / str(i)
    f = dest / "result.json"
    if material == "nominal":
        rec = read(f)
        if (rec["protocol"]["id"], rec["protocol"]["spec"], rec["protocol"]["config"],
            rec["protocol"]["repeat"], rec["protocol"]["action"], rec["protocol"]["condition"]) != (
                gid, digest(spec), digest(config), i, spec.parent.name, spec.parent.parent.name):
            raise ValueError("Different nominal mesh")
    else:
        proto = {"id": gid, "spec": digest(spec), "config": digest(config), "repeat": i}
        if not f.exists():
            args = SimpleNamespace(config=config, texture=a.texture, system_dir=a.system_dir, idle_card=True)
            record_json(f, {"protocol": proto, **compute(spec, released, dest, args)})
        rec = read(f)
        if rec["protocol"] != proto:
            raise ValueError("Different material-matched mesh")
    if expected != digest(spec):
        raise ValueError("Different action geometry")
    return rec


def score(gid, src, observations, curves, joins, specs, results, masks, old):
    sid = gid.split("__")[-1]
    rows = {}
    for i in range(2):
        primary = ("clean/keep", "clean/reduce", "damaged/keep", "damaged/reduce")
        if any((k, i) not in curves for k in primary):
            continue
        sites = {k: cap_sites(results[k, i], sid, specs[k], joins[k.split("/")[0]])[0] for k in primary}
        for target, mesh in observations.items():
            if target.startswith("repeat") and target != "repeat" + str(1 - i):
                continue
            seed = int.from_bytes(hashlib.sha256((gid + "/release").encode()).digest()[:4], "big")
            obs = sample_points(mesh, 2000, seed)
            ds = {k: distances(obs, curves[k, i]) for k in primary}
            for condition in ("clean", "damaged"):
                keep, reduce = condition + "/keep", condition + "/reduce"
                local = cKDTree(np.vstack((sites[keep], sites[reduce]))).query(obs)[0] <= 50
                key = target + "/" + condition + "/" + str(i)
                masks.setdefault(key, local)
                areas = {"global": np.ones(len(obs), bool), "local": local}
                if target == "release":
                    areas["nominal_local"] = masks[key]
                costs = {}
                for area, active in areas.items():
                    costs[area] = {k: float(v[active].mean()) if active.any() else None for k, v in ds.items()}
                if src == "nominal" and target == "release":
                    control = old["conditions"][condition]["scores"][str(i)]
                    for area in ("global", "local"):
                        if not np.isclose(costs[area][reduce] - costs[area][keep], control[area], atol=1e-8, rtol=0):
                            raise ValueError("Original retrieval margin did not replay")
                rows[key] = {"costs": costs, "local_points": int(local.sum())}
    return rows


def run(a):
    ids = read(a.pilot / "protocol.json")["ids"]
    gid = ids[0]
    sid = gid.split("__")[-1]
    base = a.pilot / sid
    old = read(a.pilot / (sid + ".json"))
    info = read(a.pilot / (sid + "_cuts.json"))
    folder = a.dataset.joinpath(*gid.split("__"))
    released = folder / (sid + "_sim.ply")
    if old["id"] != gid or digest(released) != old["released_surface"]:
        raise ValueError("Different published observation")
    specs = {c + "/" + k: base / c / k / (sid + "_specification.json")
             for c in ("clean", "damaged") for k in ("keep", "reduce")}
    native = load_garmentcode(read(specs["damaged/keep"]))
    target = load_garmentcode(read(specs["clean/keep"]))
    caps = list(cap_edges(canonical(native)).values())
    inverse = shrink_cap(native, caps, target_lengths={s: native.edge(s).length() / 1.2 for s, _ in caps}, deadband_mm=0)
    if (np.linalg.norm(samples(inverse) - samples(target), axis=1).max() > 1e-6
        or any(inverse.panels[n].placement != target.panels[n].placement for n in target.panels)
        or read(specs["damaged/keep"])["pattern"]["stitches"] != read(specs["clean/keep"])["pattern"]["stitches"]):
        raise ValueError("The clean-keep simulations cannot represent the midpoint inverse")
    props = folder.parent / "dataset_properties_default_body.yaml"
    settings = simulation_settings(props)
    cfg = yaml.safe_load(a.config.read_text())
    nominal = cfg["sim"]["config"]["material"]["garment_edge_ke"]
    matched = settings["material"]["garment_edge_ke"]
    cfg["sim"]["config"]["material"]["garment_edge_ke"] = matched
    if cfg["sim"]["config"] != settings:
        raise ValueError("Dataset and pilot differ in a second simulation setting")
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "release_material.yaml"
    if not path.exists():
        with path.open("x") as f:
            yaml.safe_dump(cfg, f)
    if yaml.safe_load(path.read_text()) != cfg:
        raise ValueError("Changed material configuration")
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "id": gid,
                "previous": digest(a.pilot / (sid + ".json")), "batch": digest(props),
                "settings": [digest(a.config), digest(path)], "edge_ke": [nominal, matched],
                "midpoint": "reuse clean/keep only after verifying inverse contour, placement and stitch order"})
    joins = {c: changed_stitches(specs[c + "/keep"], specs[c + "/reduce"]) for c in ("clean", "damaged")}
    masks = {}
    for material, config in (("nominal", a.config), ("matched", path)):
        curves, paths, quality = {}, {}, {}
        for k, spec in specs.items():
            c, arm = k.split("/")
            for i in range(2):
                parent = spec.parent if material == "nominal" else a.out / material / k
                r = solve(a, gid, material, config, spec, released, parent, i, info["conditions"][c][arm]["spec"])
                if r.get("failure"):
                    quality[k + str(i)] = {"failure": r["failure"]}
                    continue
                drape = r["drape"]
                mesh = Path(drape["final_mesh"])
                paths[k, i] = mesh
                curves[k, i] = read_surface(mesh, 10)
                quality[k + str(i)] = {m: drape[m] for m in ("static", "self_collisions", "body_collisions")}
        observations = {"release": read_surface(released, 10)}
        for i in range(2):
            if ("clean/keep", i) in curves:
                observations["repeat" + str(i)] = curves["clean/keep", i]
        rows = score(gid, material, observations, curves, joins, specs, paths, masks, old)
        record_json(a.out / (material + ".json"), {"quality": quality, "rows": rows})
        if a.nominal_only:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("pilot", "dataset", "config", "texture", "system-dir", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--nominal-only", action="store_true")
    run(p.parse_args())
