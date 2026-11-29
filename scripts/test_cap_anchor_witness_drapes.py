"""Compare two same-length sleeve placements to one independently released garment surface."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import yaml
from compare_drape_surfaces import read_surface, sample_points
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from run_paired_drape import compute
from scipy.spatial import cKDTree
from score_cap_local_surfaces import cap_sites
from test_visible_cap_scan import distances


def run(a):
    summary = read(a.witness / "summary.json")
    ids = summary["eligible_drapes"][:1]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "ids": ids,
                "witness": digest(a.witness / "summary.json"), "nominal": digest(a.config),
                "observations": "same released surface for both incoming cuts",
                "primary": "pick correct length-matched placement locally in both repeats on both cuts"})
    if not ids:
        record_json(a.out / "summary.json", {"id": None, "reason": "no two-history witness", "correct": {}})
        return
    gid, = ids
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    released = folder / (sid + "_sim.ply")
    orig = read(a.witness / (sid + ".json"))
    if orig["release_spec"] != digest(folder / (sid + "_specification.json")):
        raise ValueError("Different original pattern")
    cfg = yaml.safe_load(a.config.read_text())
    published = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")
    cfg["sim"]["config"]["material"]["garment_edge_ke"] = published["material"]["garment_edge_ke"]
    if published != cfg["sim"]["config"]:
        raise ValueError("Different setting beyond bending")
    a.config = a.out / "release_material.yaml"
    if not a.config.exists():
        with a.config.open("x") as f:
            yaml.safe_dump(cfg, f)
    if yaml.safe_load(a.config.read_text()) != cfg:
        raise ValueError("Different stored material")
    seed = int.from_bytes(hashlib.sha256((gid + "/release").encode()).digest()[:4], "big")
    points = sample_points(read_surface(released, 10), 2000, seed)
    results = {}
    for fault in ("0", "1"):
        for i in range(2):
            scores, sites, quality = {}, [], {}
            for action in ("mid", "upper"):
                spec = a.witness / sid / fault / action / (sid + "_specification.json")
                dest = a.out / sid / fault / action / str(i)
                f = dest / "result.json"
                protocol = {"id": gid, "spec": digest(spec), "config": digest(a.config), "repeat": i,
                            "fault": fault, "action": action}
                if not f.exists():
                    record_json(f, {"protocol": protocol, **compute(spec, released, dest, a)})
                r = read(f)
                if r["protocol"] != protocol:
                    raise ValueError("Different registered drape")
                if r.get("failure"):
                    quality[action] = {"failure": r["failure"]}
                    continue
                mesh = Path(r["drape"]["final_mesh"])
                quality[action] = {k:r["drape"][k] for k in ("static", "body_collisions", "self_collisions")}
                scores[action] = distances(points, read_surface(mesh, 10))
                sites.append(cap_sites(mesh, sid, spec)[0])
            row = {"quality": quality, "margins_mid_minus_upper_mm": {}}
            if len(scores) == 2:
                diff = scores["mid"] - scores["upper"]
                local = cKDTree(np.vstack(sites)).query(points)[0] <= 50
                row["local_points"] = int(local.sum())
                row["margins_mid_minus_upper_mm"] = {"global": float(diff.mean()),
                    "local": float(diff[local].mean()) if local.any() else None}
            results[fault + "/" + str(i)] = row
    correct = {}
    for which in ("local", "global"):
        margins = [(int(k[0]), v["margins_mid_minus_upper_mm"].get(which)) for k,v in results.items()]
        correct[which] = sum(m is not None and m != 0 and int(m > 0) == truth for truth,m in margins)
    record_json(a.out / "summary.json", {"id": gid, "target": digest(released), "rows": results, "correct": correct})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "config", "texture", "system-dir", "witness", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.idle_card = True
    run(args)
