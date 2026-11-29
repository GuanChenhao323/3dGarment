"""Stress-test nominal sleeve action simulations against targets of different bending stiffness."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from compare_drape_surfaces import read_surface, sample_points
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from run_paired_drape import compute
from scipy.spatial import cKDTree
from score_cap_local_surfaces import case_geometry
from test_cap_scan_translation import local_costs


def configs(a):
    original = yaml.safe_load(a.config.read_text())
    configs = {}
    for factor in (0.5, 2.0):
        spec = yaml.safe_load(a.config.read_text())
        spec["sim"]["config"]["material"]["garment_edge_ke"] *= factor
        path = a.out / f"bend_{factor}.yaml"
        if path.exists():
            if yaml.safe_load(path.read_text()) != spec:
                raise ValueError("Changed material config")
        else:
            with path.open("x") as f:
                yaml.safe_dump(spec, f)
        configs[str(factor)] = path
    if original["sim"]["config"]["material"]["garment_edge_ke"] != 1.0:
        raise ValueError("Different nominal bending stiffness")
    return configs


def score_case(a, gid, source, configs):
    sid = gid.split("__")[-1]
    meshes, points, sites, _, _ = case_geometry(a, gid, source)
    baseline = read(a.control / (sid + ".json"))
    scores, quality = {}, {}
    for material, config in {"nominal": a.config, **configs}.items():
        variant = SimpleNamespace(
            config=config, texture=a.texture, system_dir=a.system_dir, idle_card=True
        )
        for history in ("plain", "gather"):
            spec = a.references / sid / history / (sid + "_specification.json")
            for i in range(2):
                key = history + str(i)
                if material != "nominal":
                    folder = a.out / "simulations" / material / sid / history / str(i)
                    result = folder / "result.json"
                    protocol = {
                        "id": gid,
                        "repeat": i,
                        "spec": digest(spec),
                        "config": digest(config),
                    }
                    nominal = read(
                        a.references / sid / history / str(i) / "result.json"
                    )
                    if protocol["spec"] != nominal["protocol"]["spec_sha256"]:
                        raise ValueError("Different target pattern")
                    if not result.exists():
                        batch, body, _ = gid.split("__")
                        r = compute(
                            spec,
                            a.dataset / batch / body / sid / (sid + "_sim.ply"),
                            folder,
                            variant,
                        )
                        record_json(result, {"protocol": protocol, **r})
                    r = read(result)
                    if r["protocol"] != protocol:
                        raise ValueError("Different material or target")
                else:
                    r = read(a.references / sid / history / str(i) / "result.json")
                q = quality[material + "/" + key] = {"failure": r.get("failure")}
                if q["failure"]:
                    continue
                q.update(
                    {
                        n: r["drape"][n]
                        for n in ("static", "self_collisions", "body_collisions")
                    }
                )
                if material != "nominal":
                    meshes[key] = read_surface(Path(r["drape"]["final_mesh"]), 10)
                    seed = int.from_bytes(
                        hashlib.sha256((gid + "/" + key).encode()).digest()[:4], "big"
                    )
                    points[key] = sample_points(meshes[key], 20000, seed)
                for j in range(2):
                    actions = ["keep" + str(j), "repair" + str(j)]
                    if not all(k in sites for k in actions):
                        continue
                    region = cKDTree(np.concatenate([sites[k] for k in actions]))
                    costs = local_costs(
                        meshes, points, key, actions, region, np.zeros(3)
                    )
                    contrast = key + "_vs_" + str(j)
                    if material == "nominal":
                        orig = baseline["scores"][contrast]["50"]
                        if set(orig) != set(costs) or any(
                            abs(v - orig[k]["cost_mm"]) > 1e-9 for k, v in costs.items()
                        ):
                            raise ValueError("Nominal action cost failed replay")
                    scores.setdefault(material, {})[contrast] = costs
    return {"id": gid, "scores": scores, "quality": quality}


def run(a):
    views = read(a.images / "summary.json")
    proto = read(a.images / "protocol.json")
    if [proto[k] for k in ("reference", "candidate", "config")] != [
        digest(a.references / "summary.json"),
        digest(a.candidates / "summary.json"),
        digest(a.config),
    ]:
        raise ValueError("Different nominal simulation")
    if read(a.control / "protocol.json")["images"] != digest(a.images / "summary.json"):
        raise ValueError("Different nominal control")
    ids = sorted(views, key=lambda k: hashlib.sha256(k.encode()).digest())[:4]
    a.out.mkdir(parents=True, exist_ok=True)
    variants = configs(a)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "cases": ids,
            "config": digest(a.config),
            "control": digest(a.control / "summary.json"),
            "variants": {k: digest(v) for k, v in variants.items()},
            "support": digest(Path(__file__).with_name("score_cap_local_surfaces.py")),
            "distance": digest(
                Path(__file__).with_name("test_cap_scan_translation.py")
            ),
        },
    )
    if a.prepare_only:
        return
    cases = []
    for gid in ids:
        out = a.out / (gid.split("__")[-1] + ".json")
        if not out.exists():
            record_json(out, score_case(a, gid, views[gid], variants))
        case = read(out)
        if case["id"] != gid:
            raise ValueError("Different stored target")
        cases.append(case)
    counts = {}
    for material in ("nominal", *variants):
        passed = [
            sum(
                (v["repair"] - v["keep"]) * (1 if k.startswith("gather") else -1) > 0
                for k, v in c["scores"].get(material, {}).items()
                if v
            )
            for c in cases
        ]
        counts[material] = {
            "contrasts": sum(passed),
            "garments": sum(n == 8 for n in passed),
        }
    record_json(a.out / "summary.json", {"eligible": len(ids), "counts": counts})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "images",
        "references",
        "candidates",
        "control",
        "out",
        "dataset",
        "config",
        "texture",
        "system-dir",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    args.infer_joins = True
    run(args)
